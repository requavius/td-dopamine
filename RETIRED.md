# Retired results

`README.md` holds only results measured under the current model. Everything here was
measured under an earlier model, or was superseded by a later measurement under the same
one. It is kept so that nothing is lost and old claims can be checked, not to be quoted
as current. Each entry says which model produced it, what replaced it, and why it moved.

**The rule.** When a change to the model, the task or the measurement makes a README
result out of date, the new measurement goes in the README and the old one comes here,
under the model version that produced it. A result whose model version is uncertain is
re-measured or moved here; it does not stay in the README as if current. Implementations
that did not pan out are listed at the end, by the model they belonged to.

## Model versions

| version | dates | drift | reward | deadline `T_DUR` | value bootstrap | fitted | what the simulator records |
|---|---|---|---|---|---|---|---|
| V0 | 2026-03 to 2026-05 | engagement score with boredom `b` and effort cost, no accumulator | stages completed | none | none | particle filter | no decisions |
| V1 | 2026-05 to 2026-09-13 | `f·value − k·cost`, plus `b_seen·seen_miss + b_unseen·unseen_miss + b_fb·feedback` from mid-2026 | fraction right, then hard right answers `4·Σ(1 − p)/n` | 3.0 s | terminal (`V_next = 0`) | 5 parameters by pyddm, `T0` pinned at 0 | every start draw, at one cost (the recording flaw) |
| V2 | 2026-09-13 to 2026-09-21 | as V1 | hard right answers | 7.0 s | continuing | as V1; `T0` free for real people from 2026-09-15 | as V1 |
| V3 | 2026-09-21 to 2026-10-25 | `f·value − k·cost`; prediction error carried in `value`; reward lands when shown | hard right answers | 7.0 s | continuing | 2 parameters (`f`, `k`), `T0` free for real people | as V1 until 2026-09-27; then up to three stops in a row per session, and every cold start after them |
| V4 | 2026-10-25 to 2026-10-29 | as V3 | hard right answers | 7.0 s | continuing | as V3; since 2026-10-28 also `f`, `k`, γ, `BOUND` and `T0` together in closed form, and since 2026-10-29 the app's `f`, `k`, `T0` and λ in closed form | what the app records: one stop ends the session, time away and the cold start on return are not recorded, and a choice slower than `T_DUR` is still carried out |
| **V5 (current)** | since 2026-10-29 | as V3; giving up on a question discounts what it adds by γ to when it lands, which with feedback hidden is with the score | hard right answers | 7.0 s | continuing | as V4 | as V4 |

Changes under V3 that did not change the model: the information-seeking controller and
redo-prompt settings (2026-10-11), the package restructure (2026-10-11, regression tests
reproduce every seeded output), and the move of the experiments and figures into the
repo, with seeded recovery sweeps (2026-10-20). Only the sweeps' tables were re-run.

V4 changes no equation. It changes what a simulated person does and what is recorded of
it (see "The recording flaw in V1 to V3"), which changes every seeded output, so every
simulated result was re-measured. Changes alongside it that leave seeded output alone:
the lapse mixture is passed to pyddm explicitly at its default, simulated redo records
log the error they were decided after (as the app's do), and `experiments/value_checks.py`
replaces two hand measurements.

`f` values are on different scales across versions: with γ held fixed, `f` is identified
only up to γ, `ACHIEVEMENT_SCALE` and the bootstrap, all of which changed between V1 and
V2.

Changes under V4 that did not change the model (2026-10-28): γ, and in one experiment
`BOUND` and `T0` as well, can be fitted per person instead of held at 0.9 and 1.5 (README,
"Fitting the discount factor" and "The bound can be fitted"); a closed-form likelihood
(`temporal/fastlik.py`) that matches pyddm's; and the simulator records the achievement
reward as it accrues, which changes no draw (the regression tests pass unchanged). No
earlier result was re-measured: every result fitted with γ at 0.9 stands, under that
condition. What these changes retired is listed below, under "Claims withdrawn under
V4".

Two optional features were added under V4 on 2026-10-28, both off by default, so every
seeded output is unchanged (the regression tests pass unchanged).
- **Redos at the end of the set** (`Simulation(end_redos=True)`, `Environment.end_redos`,
  `controller.REDO_END`). With feedback hidden, the misses are offered for redo on the
  end-of-set screen instead of not at all.
- **A countdown on the redo prompt** (`temporal/model/pressure.py`,
  `Environment.pressure`, `UserParams.pressure`). The person's bound on the prompt drops
  to `pressure` × `BOUND`, and the prompt closes without a redo at 3 s.

The app has had end-of-set redos since 2026-10-28, as a setting that is off by default,
along with the end-of-set score every hidden set now ends on. That changes no seeded
output either. `fastlik.neg_log_likelihood` also takes a bound and a deadline per decision
now, which changes no likelihood computed before.

Changes under V4 on 2026-10-29, each off by default, so every seeded simulator and
controller output is unchanged (the regression tests pass unchanged):
- **The score display is a model setting** (`Simulation(show_score=False)`,
  `Environment.show_score`). With the score hidden a set pays the fraction right, whatever
  reward the person otherwise values: what is shown is the reward.
- **"Repeats"** (`Environment.forced`, review mode `forced`): every seen miss is redone
  in the next slot with no decision.
- **Set length** (`Environment.stage_amt`) is carried into a simulation by `fork`, `apply`
  and `run`.
- **The countdown's length is a setting** (`Environment.countdown`, 3 s by default, as
  `REDO_DEADLINE`), so a controller can choose a 2 or 5 s countdown as well.
- **An end-of-set redo's outcome can be shown** (`Simulation(end_feedback=True)`,
  `Environment.end_feedback`). What a right one earns then lands as more reward on the
  set's last step (`value.late_reward`), and the next prompt and start decision carry it.
  Off, nothing lands, as before, so `controller.REDO_END` and the feedback-blocks result
  are unchanged. The app shows it, so `AppController`'s end-of-set settings have it on.
- **The app runs `AppController`** instead of `InfoController`: the same score over 1104
  settings, the four above among them, with the countdown in the app as well, and fitted
  in closed form with λ (README, "The app's controller"). `InfoController` and its 96
  `CANDIDATES` are unchanged, so every controller result stands for the controller it
  names. The scripted app session in the regression tests was re-recorded because a set
  start now records its settings; the rest of that session is unchanged.
- **The experiments' shadow learners take an end-of-set redo's late reward**
  (`experiments.gamma_profile.GridShadow._extra_question`), so the values a five-parameter
  fit reads stay the person's when that redo's outcome is shown. No saved result before
  2026-10-29 had it shown, so none changes.

V5 (2026-10-29) changes one equation: the value the give-up decision reads
(`persistence.conditions`). What a right answer would add is discounted by γ to when it
lands: at once with feedback shown, as before, and with the end-of-set score with it
hidden, γ^(n − 1 − s) at slot s of a set of n. Until V5 the give-up decision counted it as
landing at once whatever was shown. The start and redo decisions have discounted reward to
when it lands since V3 ("Feedback is timing, not reward" in the README). A run in which
feedback is never hidden, or in which nobody can give up, gives the same seeded output as
under V4. Every other run changes, so every result was re-run (README, "Reproducing every
result"). Part of the same change:

- every simulated give-up record keeps its wait (`lands_in`). An app record gives its slot
  and whether feedback was shown, and `persistence.lands_in` rebuilds the wait from them;
- `controller.estimate_patience` takes the γ its fit discounts by. The five-parameter
  planners (`experiments/controller_full.py`, `experiments/controller_all.py`) pass their
  γ estimate, and everything else uses 0.9;
- `GridShadow` records each give-up's carried error under every γ on its grid
  (`delta_by_g`), which no result reads yet;
- every experiment's `conditions.json` records the model version (`temporal.MODEL_VERSION`).

---

## V4, retired 2026-10-29 (the give-up discount)

These are the README's V4 results that V5 changed, copied as they stood on 2026-10-29.
Each was re-run under V5 with the same command, and the README has the new numbers. The
results V5 left as they were stay in the README, which says so. Cross-references ("above",
"see ...") point to the README as it was then. The results files are in git history
(commit `16e1b65`).

Claims fixed before a run whose verdict changed:

- **P1** (measuring against reward planning, `k`): failed at 1.7 SE under V4, passes at
  2.26 SE under V5.
- **L2** (five-parameter recovery, observed-information SEs): failed on `T0`'s coverage
  (89.2%), holds (91.6%).
- **H2** (pooling helps `k` at 100 start decisions): failed at 1.8 SE, holds at 2.03 SE.
- The feedback grid's per-person claim held for none of 16, and holds for one.
- Feedback depending on γ held for three of five people, and holds for four (f 1.0, k 1.0
  joins).

Descriptive differences that crossed 2 SE one way or the other: the reward planner's `k`
gain from redo prompts (2.1 SE under V4, 0.9 under V5), the five-parameter planner's lead
on `f` and `k` at 100 ticks (beyond 2 SE, then not), `InfoController`'s `f` gain over
reward planning in the end-of-set comparison (beyond, then 1.5 SE), the countdown's `T0`
gain (2.4 SE, then 1.93), and the Ds planner's `k` gain over `InfoController` over 384
settings (2.0 SE, then 1.6). The six-parameter planner's `k` error against `InfoController`
changed sign, from higher (1.3 SE) to lower (0.5 SE).

### Prediction error is a large part of the variation in value

*2026-10-25 · `python -m experiments.value_variation`*

On the question-type task the target keeps `p` away from 1, so `δ` stays alive: the carried
error's standard deviation is 50% of value's (44% to 57%). Eight fits of 700 decisions (the
four people of the persistence test × 2 seeds, settings switched by random probes) give `f`
RMSE 0.033, `k` RMSE 0.062, value sd 0.38 to 0.44 and `corr(value, cost)` +0.35 to +0.64. On
the single-`diff` task a learner masters the fixed difficulty, so `p → 1` and `δ` shrinks.

### The carry table (from "How value and cost together decide what can be measured")

**Carrying prediction error into value** (2026-09-21) changes the correlation only a
little. On the question-type task at the default setting, `f = k = 0.8`, 400 decisions,
means over 8 seeds (2026-10-25, `python -m experiments.value_variation`):

| | corr(V(0), cost) | corr(δ, cost) | corr(value, cost) | sd of value, V(0) → with δ |
|---|---|---|---|---|
| feedback on | +0.10 | +0.19 | +0.20 | 0.259 → 0.313 |
| feedback off | +0.12 | +0.18 | +0.22 | 0.247 → 0.316 |

At a held setting the correlations are small and positive: carrying the error adds about
0.1 to `corr(value, cost)`, and about 0.06 to the sd of value. Under V3 the same runs gave
negative correlations (−0.29 to −0.34, `RETIRED.md`); the sign changed with the session fix,
and the V3 explanation for it went with it. What matters for identification is the
magnitude. At about 0.2 here, and 0.35 to 0.64 under random probing (above), cost is far
from proportional to value, and `f` and `k` are recovered (RMSE 0.033 and 0.062 in the
probed runs).

### How often the error hits `DELTA_CLIP` (from "Known limitations")

- **The prediction error is clipped at `±DELTA_CLIP` (1.0)** so `value` stays on a bounded
  grid. At the default setting it binds on 0.2 to 0.8% of start decisions with feedback shown
  and 0.7 to 0.8% with it hidden. With redo prompts in place of review it binds on 0.3 to
  0.5% and 0.5 to 1.2% of start decisions, and on none of the redo decisions. Ranges are over
  four people, f, k = 0.8/0.8, 1.2/0.4, 0.6/1.2, 1.2/1.2, 2 seeds × 300 start decisions each
  (2026-10-25, `python -m experiments.value_checks`).

### Which difficulty and whether to show feedback; lockout

Which target keeps people engaged and earns the most reward, and does showing right/wrong
help? These runs use no controller: one setting is held for each whole run.

*2026-10-25 · `python -m experiments.task_choice`*

Question-type task, skips on, one setting held for each run of 300 ticks, review 0.25,
skipped questions dropped. The target is the predicted chance of a right answer each
question is aimed at. It is a prediction from the ratings; the chance actually achieved was
not recorded. γ = 0.9, `ACHIEVEMENT_SCALE = 4`, continuing bootstrap, `T_DUR = 7.0`.

Claims fixed before the run (paired on seed):

- a peak is determined if it beats both neighbouring targets beyond 2 SE;
- the feedback crossover is established if shown − hidden is positive beyond 2 SE at one
  target and negative beyond 2 SE at a harder one.

"Engagement by difficulty" and "Reward by difficulty" run with feedback shown, so V5 left
them as they were, and they are still in the README.

#### Showing feedback, one person

Feedback shown − hidden, `f = k = 0.8`, 96 paired seeds:

| target | 90% | 75% | 60% | 45% | 30% | 20% |
|---|---|---|---|---|---|---|
| P(start) | **+0.027 ± 0.008** | **+0.021 ± 0.006** | **+0.015 ± 0.003** | **+0.019 ± 0.007** | **+0.069 ± 0.016** | +0.009 ± 0.014 |
| share of ticks away | **−0.056 ± 0.009** | **−0.071 ± 0.014** | **−0.065 ± 0.008** | **−0.079 ± 0.018** | **−0.119 ± 0.024** | −0.029 ± 0.015 |
| total reward | **+2.3 ± 0.8** | **+4.1 ± 2.0** | +1.7 ± 1.3 | +5.9 ± 3.0 | **+19.7 ± 5.0** | +5.4 ± 2.9 |

- **Showing feedback raises engagement at every target but the hardest**, by 0.015 to 0.069
  in P(start) and 5.6 to 11.9 points less time away, each beyond 2 SE. At 20% both are
  within 2 SE. A seen right answer lands as reward at once, instead of being discounted to
  the end of the set.
- **On reward it helps at three targets and is undetermined at the other three.** It is
  ahead beyond 2 SE at 90%, 75% (2.05 SE, the narrowest) and 30% (3.9 SE), and never behind.
  At hard targets a run's total depends heavily on runs of luck, so the paired difference
  varies several times more than at 90%.
- **No crossover.** Hiding feedback never won on reward beyond 2 SE, so by the rule above the
  crossover is absent. The earlier result that pointed to a flip at 30% is in `RETIRED.md`.

**The five people of the first table, per person** (added 2026-10-28, after the results were
known; `python -m experiments.intervals`). Shown − hidden in P(start), each person's mean
over six targets and 16 paired seeds. Each seed is first averaged over the six targets, so
a person's interval is a t interval over 16 values (15 df):

| person | shown − hidden, P(start) [95% interval] |
|---|---|
| f 0.4, k 0.4 | +0.034 [+0.025, +0.042] |
| f 0.6, k 1.2 | +0.020 [−0.015, +0.054] |
| f 0.8, k 0.8 | +0.016 [+0.002, +0.030] |
| f 1.0, k 1.0 | +0.028 [+0.009, +0.047] |
| f 1.2, k 0.4 | +0.021 [+0.005, +0.036] |
| **across the five** (t, 4 df) | **+0.024 [+0.015, +0.033]** |

All five are above zero. A one-sample test on the 30 person × target means gives the same
mean with p = 6e-5, but it treats the six cells of one person as independent, so its p is
too small.

#### Across people

*2026-10-25 · `python -m experiments.feedback_grid`*

The 16 people of the grid, six targets, shown and hidden, 16 paired seeds each. Claims
fixed before the run:

- showing feedback never lowers engagement if at most 4 of the 96 person × target cells fall
  below zero beyond 2 SE, and none beyond 3 SE;
- for a person, it raises engagement if it helps beyond 2 SE at every target where that
  person starts at least 10% of the time with feedback shown.

Findings:

- **The first claim fails, on one cell**: f 0.6, k 1.0 at a 20% target, where P(start) was
  0.49 shown and 0.55 hidden (−0.060 ± 0.018, 3.2 SE). No other cell fell below zero beyond
  2 SE, and 73 of 96 were positive. That cell is one of 96 tests and should not carry weight
  alone, but the claim as fixed does not hold.
- **The per-person claim held for none of 16**; 16 seeds per cell are too few. Pooled over
  targets (descriptive), showing feedback raised P(start) beyond 2 SE for 8 of 16 people, by
  0.015 to 0.032: exactly the eight with `k ≤ 0.6`.
- **By difficulty, over all 16 people** (256 paired runs per target), shown − hidden; P(start)
  is beyond 2 SE at every target but 20%, and reward where bold:

  | target | 90% | 75% | 60% | 45% | 30% | 20% |
  |---|---|---|---|---|---|---|
  | P(start) | +0.012 | +0.017 | +0.019 | +0.020 | +0.037 | +0.001 |
  | total reward | +0.7 ± 0.5 | **+2.4 ± 1.1** | **+3.0 ± 1.3** | +4.3 ± 2.4 | **+5.8 ± 2.0** | +3.4 ± 1.8 |

- **f and k set the two ends of the engagement curve** (feedback shown). At a 90% target
  P(start) is 0.20 to 0.57 for `f = 0.2` and 0.78 to 0.91 for `f = 1.5`: easy questions lose
  low-`f` people most. At 20% it is 0.67 to 0.94 for `k = 0.2` and 0.07 to 0.36 for
  `k = 1.5`. The best target ranges from 30% to 75% across the 16 people. Single peaks are
  noisy at 16 seeds; the two ends are not.

#### Feedback by γ

*2026-10-28 · `python -m experiments.gamma_feedback`*

Every result above is at γ 0.9. Feedback only moves reward in time, and only discounting
makes that matter. Discounted to a set's first slot, one lump at the last of its 4 slots is
worth 0.27 of the same achievement paid slot by slot at γ 0.5, 0.85 at 0.9, and 0.99 at
0.99.

The task and the five people of the first table, at γ 0.5, 0.7, 0.8, 0.9, 0.95 and 0.99,
all six targets, 32 seeds paired across γ, target and feedback (`ACHIEVEMENT_SCALE` 4,
continuing bootstrap, `T_DUR` 7.0 s). Claim fixed before the run: the effect depends on γ
for a person if P(start) shown − hidden, averaged over targets, differs between γ 0.5 and
0.99 by more than 2 SE.

- **It holds for three of five**: f, k = 0.8/0.8 (+0.036 at 0.5, −0.002 at 0.99), 0.4/0.4
  (+0.053, −0.014) and 1.2/0.4 (+0.071, −0.002), all three about zero from γ 0.95 on. For
  0.6/1.2 (+0.029, +0.014) and 1.0/1.0 (+0.024, +0.010) the drop is within 2 SE.
- **Reward and time away follow the same course** (no claim). Showing feedback cut the share
  of ticks away by up to 0.19 (1.2/0.4 at γ 0.8), and by at most 0.04 at γ 0.95 and above.
- So the effect of feedback on starting is a measure of discounting, which
  `experiments/gamma_blocks.py` uses ("Feedback switched in blocks", under "Fitting the
  discount factor").

#### Lockout

*2026-10-25 · `python -m experiments.lockout`*

Lockout is a run in which the person almost never starts again, defined before the run as a
start rate below 0.10 over the start decisions the run records. Four effort-averse people
(f, k = 0.6/1.0, 0.6/1.2, 1.0/1.2, 1.0/1.5), targets 75, 60 and 45%, 64 paired seeds each,
300 ticks. Claims fixed before the run: lockout is more common with feedback hidden, pooled
and for each person.

- **Neither holds.** Pooled, 1.8% against 1.7% of 768 runs (14 and 13), +0.001 ± 0.001. Per
  person, it holds for none.
- **The definition no longer finds what it was written for.** A session now ends at its first
  stop, so a recorded start rate below 0.10 is rare; a person who withdraws shows it as time
  away instead. Measured that way (descriptive), feedback hidden kept the four away 9.0 ±
  0.8 points more of the time (0.61 against 0.52, 0.76 against 0.72, 0.54 against 0.41 and
  0.71 against 0.62 per person). In runs that did not lock out, showing feedback raised the
  start rate by 0.010 to 0.034.

### Skips do not help estimate f and k

*2026-10-25 · `python -m temporal recovery --mode persistence --reps 3`*

Twelve simulated people (4 profiles × 3 reps) who can give up on questions, 300 start
decisions each (about what a person gives), settings switched at random:

| fitted from | f RMSE | k RMSE |
|---|---|---|
| decisions only | **0.047** | **0.219** |
| answer and skip times only | 0.648 | 0.431 |
| both, jointly | 0.052 | 0.187 |

- **Adding answer and skip times changes neither parameter detectably.** Paired over the
  twelve, squared error with both minus decisions only is +0.0005 ± 0.0008 for `f` and
  −0.0130 ± 0.0194 for `k`. The fit factorial below finds the same on 32 people.
- **Times alone cannot place `f`.** A question's value, `p(1 − p)`, hardly varies across
  questions, while its cost, `1/p`, varies about 4×, so skip times mostly measure `k`, which
  the redo prompts already carry.
- So `f` and `k` are fitted from decisions, and time on questions sets only patience: times
  would add a likelihood and its assumptions for no detectable gain. (Under V3 they made
  both worse.)

### What each part of the fit contributes, alone and together

*2026-10-25 · `python -m experiments.fit_factorial`*

The 32 people of the controller comparison (grid × 2 seeds), the app's task, 300 start
decisions, true non-decision time 0.3 s, true patience 10 s. Each dataset is fitted 8 ways:
timed-out trials kept or dropped, `T0` fitted or pinned at 0, and answer and skip times
added or not (at a fixed 10 s patience, their best case). Claims fixed before the run: a
choice matters alone if switching only it worsens squared error beyond 2 SE; two choices
interact if the bias from switching both differs from the sum of switching each, beyond 2
SE.

| timeouts | T0 | times | f RMSE | k RMSE | f bias | k bias |
|---|---|---|---|---|---|---|
| **kept** | **fitted** | **no** | **0.042** | **0.047** | −0.2% | −0.6% |
| dropped | fitted | no | 0.051 | 0.155 | +8.6% | +15.0% |
| kept | pinned | no | 0.275 | 0.144 | −20.5% | −15.8% |
| kept | fitted | yes | 0.035 | 0.083 | −1.3% | −3.9% |
| dropped | pinned | no | 0.267 | 0.115 | −13.5% | −3.2% |
| dropped | fitted | yes | 0.045 | 0.101 | +5.9% | +3.4% |
| kept | pinned | yes | 0.270 | 0.125 | −20.0% | −14.2% |
| dropped | pinned | yes | 0.264 | 0.098 | −14.0% | −7.2% |

- **Pinning `T0` costs the most**: about six times the `f` error (0.275 against 0.042), with
  `f` 13 to 21% low whatever else is done. It matters alone beyond 2 SE for both parameters.
  Dropping timed-out trials matters alone for `k` (beyond 2 SE), not for `f`. Adding times
  matters for neither alone (`f` −0.0006 ± 0.0004, `k` +0.0047 ± 0.0041 in squared error).
- **Every pair interacts beyond 2 SE**, by 1.5 to 8.3 percentage points of bias, mostly by
  cancelling: dropping timeouts pushes the estimates up, while pinning `T0` and adding times
  push them down. Dropping timeouts and adding times together leaves little mean bias
  (+5.9%, +3.4%), yet `k`'s error is 0.101 against 0.047. Report error, not only bias.
- **The pipeline holds with a real non-decision time**: `T0` recovered at 0.31 ± 0.03 s;
  8.9% of decisions timed out; 173 skips per person on average.

### Patience can be recovered

*2026-10-25 · `python -m temporal recovery --mode patience --reps 3`*

Twelve simulated people (4 profiles × 3 reps), 300 start decisions each, settings switched
at random. `f` and `k` were fitted from decisions, then patience from time on questions,
once with the fitted `f` and `k` and once with the true ones:

| true patience | fitted with fitted `f`, `k` (3 reps) | give-ups per person |
|---|---|---|
| 2 s | 1.4, 1.7, 2.1 s | 289 to 784 |
| 5 s | 4.6, 4.9, 5.7 s | 40 to 64 |
| 10 s | 10.1, 11.4, 13.7 s | 17 to 55 |
| 20 s | 21.7, 29.6, 30.0 s | 2 to 58 |

- **Errors in `f` and `k` add little**: patience was off by a factor of 1.26 with the fitted
  `f` and `k`, against 1.21 with the true ones (root mean square of the log error).
- Someone who gives up at a glance (2 s) was never mistaken for a patient person (10 s). The
  most patient person was fitted too patient in two of three reps (about 30 s).
- With no give-ups patience is not identified, so the controller keeps the 10 s default
  until there is one.

### Fitting the discount factor (2026-10-28)

The results above hold γ at 0.9, as the app's fit does. If a person's γ differs, the wrong
γ mostly rescales value and `f` absorbs it: on the app's task `f` comes out 62% too low at
γ 0.7 and 57% too high at γ 0.95 (table below). Fitting γ removes that bias.

*`python -m experiments.gamma_profile`*

- **People and task**: (f, k) = (0.8, 0.8), (1.2, 0.4), (0.6, 1.2) × true γ 0.7, 0.8, 0.9,
  0.95 × 5 seeds, 60 people, each on the app's task for 300 start decisions plus their redo
  decisions (about 420 per person).

<details>
<summary>How γ is fitted, and the statistics</summary>

- **How γ is fitted**: the person learns at their own γ. Shadow learners at each γ of a grid
  (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99) replay the same rewards, as the app could
  replay a person's record, and give each decision's value under that γ. `(f, k)` is fitted
  at every grid γ, and the γ with the lowest −log L is the estimate. α 0.05, `BOUND` 1.5,
  `SIGMA` 0.7 and `T0` 0 are shared by person and fit, so γ is the only constant that
  differs.
- **Statistics**: the grid γ values within 1.92 of the lowest −log L form a 95%
  likelihood-ratio interval (Wilks: twice the drop in log-likelihood is χ² with 1 df, whose
  95% point is 3.84). Each grid point's fit is a pyddm fit, so value is rounded to 0.05, as
  in every pyddm fit here. Bias is (estimate − true) / true, mean ± SE over a cell's 15 runs
  or all 60.

</details>

Claims fixed before the run:

- **P1**: the estimate is the true γ or its grid neighbour in at least 80% of runs.
- **P2**: every grid γ more than 0.1 from the estimate costs at least 1.92 in −log L (a 95%
  likelihood-ratio interval inside ±0.1) in at least 80% of runs. As first written, P2 had
  no run-level threshold; the 80% was added on 2026-10-28, after the run had started and
  before any result was read.

| true γ | estimate = truth | `f` bias, γ fitted | `k` bias, γ fitted | `f` bias, γ held at 0.9 | `k` bias, γ held at 0.9 |
|---|---|---|---|---|---|
| 0.7 | 15 of 15 | +0.7 ± 1.1% | +1.4 ± 1.4% | −62 ± 1% | +17 ± 2% |
| 0.8 | 15 of 15 | +0.4 ± 1.4% | −2.0 ± 1.6% | −46 ± 1% | +4 ± 2% |
| 0.9 | 15 of 15 | +0.7 ± 1.0% | +0.7 ± 1.1% | +1 ± 1% | +1 ± 1% |
| 0.95 | 15 of 15 | −0.4 ± 0.8% | −2.2 ± 1.3% | +57 ± 1% | −8 ± 4% |

- **P1 and P2 hold in all 60 runs.** The profile is steep: one grid step from the truth costs
  8 to 230 in −log L in most runs, and the smallest rise anywhere was 0.4 (γ 0.6 for a
  person at 0.7, inside ±0.1).
- **With γ fitted, `f` and `k` are unbiased**: +0.3 ± 0.5% and −0.5 ± 0.7% pooled, and no
  person is off by more than 12%.
- **What it does not show.** Every true γ was a grid point, so "the estimate is the truth"
  means correct to the grid's resolution (0.05 to 0.1), not a measured precision. Fitted
  continuously, with the bound and `T0` free too, γ is measured to about ±0.03 ("The bound
  can be fitted"). Every person shared α, `BOUND`, `SIGMA` and the reward with the fit, the
  best case, which the next study relaxes. The simulated person is paid the end-of-set
  reward with feedback hidden, as the app's score has shown it since 2026-10-28. Only three
  combinations of `f` and `k` were run.

#### When other constants are wrong

*`python -m experiments.gamma_robustness`*

The same task, people and grid, but each person differs from the fit in one more constant,
and the fit is not told:

- a person's own `BOUND` applies to their start, redo and give-up draws only, while the
  controller's rollouts and every fit keep 1.5;
- a person who values the fraction right learns from that reward, while the shadow learners
  that give the fit its values are paid `1 − p`, as the app would compute;
- a person's own α drives their learning, while the shadow learners keep 0.05.

True γ 0.8 and 0.95, 2 seeds per person (6 runs per cell), on seeds distinct from the
profile runs (the profile's seed plus 1000 · (1 + level index + 10 · factor index)). The
last column holds γ at 0.9 as well, so there both γ and the other constant are wrong.
Claim fixed before the run, **R1**: the estimate is within one grid step of the truth in at
least 80% of runs at every level.

| person differs in | true γ | estimate | `f` bias at the estimate | `k` bias at the estimate | `f` bias, γ held at 0.9 |
|---|---|---|---|---|---|
| `BOUND` 1.0 | 0.8 | 6 of 6 exact | +58 ± 7% | +57 ± 5% | −11 ± 4% |
| `BOUND` 1.0 | 0.95 | 6 of 6 exact | +52 ± 2% | +47 ± 6% | +145 ± 4% |
| `BOUND` 2.0 | 0.8 | 6 of 6 exact | −28 ± 1% | −27 ± 1% | −61 ± 1% |
| `BOUND` 2.0 | 0.95 | 6 of 6 exact | −26 ± 1% | −26 ± 1% | +17 ± 1% |
| values the fraction right, not `1 − p` | 0.8 | 4 exact, 2 one step off | −52 ± 4% | −22 ± 8% | −73 ± 2% |
| values the fraction right, not `1 − p` | 0.95 | 6 of 6 exact | −54 ± 3% | −22 ± 8% | −25 ± 5% |
| α 0.01 | 0.8 | 5 exact, 1 one step off | −10 ± 7% | −26 ± 7% | −54 ± 1% |
| α 0.01 | 0.95 | 3 exact, 3 one step off | −36 ± 7% | −36 ± 10% | −20 ± 1% |
| α 0.025 | 0.8 | 6 of 6 exact | −5 ± 3% | −3 ± 1% | −49 ± 2% |
| α 0.025 | 0.95 | 6 of 6 exact | −24 ± 1% | −20 ± 6% | +21 ± 1% |
| α 0.1 | 0.8 | 6 of 6 exact | +3 ± 1% | +5 ± 2% | −45 ± 1% |
| α 0.1 | 0.95 | 6 of 6 exact | +16 ± 2% | +13 ± 4% | +85 ± 2% |
| α 0.2 | 0.8 | 6 of 6 exact | +4 ± 1% | +7 ± 1% | −44 ± 1% |
| α 0.2 | 0.95 | 4 exact, 2 one step off | +51 ± 16% | +21 ± 8% | +104 ± 2% |

- **R1 holds at every level** (84 runs: the true γ in 76, one grid step off in 8, never
  further). γ survives a wrong bound, reward or learning rate; `f` and `k` do not.
- A wrong bound scales `f` and `k` by about the same factor, which fitting the bound removes
  ("The bound can be fitted").
- A person who values the fraction right gets `f` about half its true value even with γ
  fitted, and no fitted parameter absorbs that. Choosing the reward by likelihood removes it
  ("Measuring the learning rate and the reward").
- A wrong learning rate costs little at γ 0.8 (`f` within 10%) and a lot at γ 0.95 (`f`
  −36% at α 0.01 to +51% at α 0.2): a patient learner's value depends on many sets, so how
  fast it was learned matters more.

"Where the information about γ comes from" is unchanged under V5 and still in the README.

#### Feedback switched in blocks

*2026-10-28 · `python -m experiments.gamma_blocks`*

Hiding feedback moves a set's reward to its end without changing the total, so how much
less a person starts after hidden sets depends on γ, not on `f`. Two arms, paired on person
and seed, no controller, one fixed setting (aim 60% right, no scheduled review, redo
prompts): feedback on for 25 start decisions and off for 25, alternating, against on
throughout. The profile design's people and true γ, 2 seeds each (24 pairs). As in the
profile, the simulated person is paid the end-of-set reward with feedback hidden, as the
app's score has shown it since 2026-10-28. Sharpness is the rise in −log L from the
true γ to the best grid γ more than 0.1 away.

Claims fixed before the run: **B1**, the profile's P1 and P2 hold in at least 80% of the
blocks arm's runs; **B2**, sharpness is higher with blocks than without, paired, beyond 2
SE.

| true γ | sharpness, feedback always on | in blocks |
|---|---|---|
| 0.7 | 11.0 | 16.0 |
| 0.8 | 24.8 | 48.4 |
| 0.9 | 88.5 | 137.4 |
| 0.95 | 146.7 | 182.2 |

- **B1 and B2 hold.** P1 and P2 held in all 24 runs of both arms. Blocks raised sharpness by
  28.3 ± 4.9 (5.8 SE), although those sets had no redo prompts while feedback was off, and
  the blocks arm had 138 redo decisions per run against 247.
- `f` at the estimated γ was unbiased in both arms (blocks +1 ± 2%, always on −1 ± 1%).
- So switching feedback on a schedule is a cheap way to measure γ better. The app shows the
  end-of-set score this relies on since 2026-10-28 ("Playing").

### Measuring the learning rate and the reward (2026-10-28)

With γ and the bound fitted, two things are still assumed: the learning rate α (0.05), and
the reward, right answers worth `1 − p` ("achievement") rather than the fraction right
("accuracy"). Both can be replayed the way γ is.

*`python -m experiments.alpha_reward`*

- **Shadow learners** run at every γ from 0.50 to 0.99 (steps of 0.01), every α in 0.01,
  0.015, 0.025, 0.035, 0.05, 0.07, 0.1, 0.14 and 0.2 (about √2 apart), and under both
  rewards, each paid what its reward pays for the same answers.
- **People**: 64 from a seeded Latin hypercube over `f` and `k` (0.2 to 1.5), γ (0.6 to
  0.97), `BOUND` (1.0 to 2.0), `T0` (0 to 0.4 s) and log α (0.01 to 0.2). Even-numbered
  people value achievement and odd-numbered ones accuracy. Each plays the app's task (whose
  `InfoController` assumes γ 0.9, α 0.05 and achievement) for 300 start decisions plus
  their redo decisions.
- **The fit**: for each grid α and each reward, all five parameters are fitted by maximum
  likelihood (γ continuous). That gives a profile of −log L over α for each reward. α̂ is
  the vertex of a parabola in log α through the lowest grid point and its neighbours. The
  95% interval is where the profile is within 1.92 of its minimum. The chosen reward is the
  one with the lower minimum.

Claims fixed before the run:

- **A1**: under the true reward, α̂ is within a factor of 1.5 of the truth in at least 80% of
  runs.
- **A2**: its 95% interval contains the truth in at least 90%.
- **R1**: the reward with the lower minimum is the true one in at least 90%.

- **A1 does not hold: α is measured, but loosely.** α̂ was within a factor of 1.5 of the
  truth for 53% of people. The median error was 39%, and r(log α̂, log α) was 0.66.
- **A2 holds, with wide intervals.** They covered the truth for 95% of people and span a
  factor of 5.1 end to end at the median: from 300 start decisions plus redos, the data say
  roughly which decade α is in, and not much more.
- **R1 holds: which reward a person values can be measured.** The true reward was chosen for
  63 of 64 people (all 32 who value accuracy, 31 of 32 who value achievement). The median
  margin in −log L was 7.6 for accuracy and 22.5 for achievement.
- **Choosing the reward removes the bias that no fitted parameter absorbed.** Bias in `f` for
  people who value accuracy:
  - the current fit (α 0.05, achievement assumed): −52.9 ± 1.9% (RMSE 0.509)
  - α fitted, achievement still assumed: −50.4 ± 1.9% (RMSE 0.474)
  - α and the reward both chosen by the profile: +3.7 ± 2.5% (RMSE 0.109)

  Their `k` moves from −19.7 ± 3.2% to +1.7 ± 1.3%. For people who value achievement,
  choosing costs little: `f` +2.1 ± 2.7% (RMSE 0.138) the current way, +6.6 ± 3.7% (RMSE
  0.110) with both chosen. Fitting α alone cut their `f` RMSE from 0.138 to 0.084. γ's mean
  bias was within 1% under every fit.

### The bound can be fitted: f, k, γ, BOUND and T0 together

*`python -m experiments.recovery_lhc` · results 2026-10-28; histories in
`results/recovery_lhc/histories/`, fits in `results/recovery_lhc/fits.csv`*

All five parameters fitted at once, by maximum likelihood with the closed-form likelihood,
from the data the app records.

- **People**: 100 from a seeded Latin hypercube over `f` and `k` in 0.2 to 1.5, γ in 0.6 to
  0.97, `BOUND` in 1.0 to 2.0 and `T0` in 0 to 0.4 s
  (`scipy.stats.qmc.LatinHypercube(d=5, seed=20261028)`, scaled to those ranges). Person `i`
  is simulated with seed `20261028 + i`, so every machine draws the same people and
  `--people` only says which to run.
- **Task**: the app's (its `InfoController` plans with γ 0.9 and `BOUND` 1.5, as the app
  does), for 300 start decisions plus their redo decisions. α is 0.05 for person and fit.

<details>
<summary>How the fit and its standard errors were computed</summary>

- **Value at any γ**: each history is saved once with each decision's value under every γ
  from 0.50 to 0.99 in steps of 0.01, and a cubic spline joins those 50 values, so the
  likelihood is smooth in γ. The fit uses value before rounding, while the person's own
  draws used value rounded to 0.05: a small misspecification the fit carries.
- **The fit**: `fastlik` over `f`, `k` in [0, 3], γ in [0.5, 0.99], `BOUND` in [0.5, 3] and
  `T0` in [0, 0.5] s, by differential evolution (seeded by the person's index), then
  L-BFGS-B from its best point. The same data are also fitted the current way: γ 0.9 and
  `BOUND` 1.5 pinned, the same search over `f`, `k` and `T0`.
- **Standard errors, two ways.** *Observed*: the Hessian of −log L at the estimate by
  central differences (steps 0.01 for `f`, `k` and `BOUND`, 0.005 for γ and `T0`),
  recomputed at half the steps to check that the step does not matter. A fit within two
  steps of a parameter bound has no valid Hessian there; it is counted and left out of L2
  and L3. *Fisher at the truth*: `I = Σ_decisions Σ_outcomes (∂p/∂θ)(∂p/∂θ)ᵀ / p`. The
  outcomes are each choice in 0.01 s bins up to `T_DUR`, plus undecided. `p` comes from
  `fastlik` (lapses and `T0` included), and the derivatives from central differences with
  the same steps. It is conditional on the values and costs the decisions actually had.
  Either way, the SEs are the square roots of the diagonal of the inverse (`I⁻¹` for
  Fisher), and the correlation of γ with `f` is `(I⁻¹)_fγ / √((I⁻¹)_ff (I⁻¹)_γγ)`.
- **Calibration**: for each parameter, `z = (estimate − true) / SE`. Honest SEs make `z`
  close to standard normal: SD near 1, and about 95% of `|z|` under 1.96.

</details>

Claims fixed before any fit:

- **L1**: report RMSE, bias and r for each parameter (no threshold; the numbers are the
  result).
- **L2**: over fits away from a parameter bound, `z` with SE from the observed information
  has SD within 0.8 to 1.25 for every parameter, and the truth is within ±1.96 SE in 90 to
  98% of fits.
- **L3**: the same, with SE from the Fisher information at the truth.
- **L4**: report the correlation of γ with `f` from the inverse Fisher information.

100 people, 722 recorded decisions each on average (389 to 878; 422 of them redo
decisions):

| | RMSE | bias (mean of recovered − true) | r | SD of z, observed | coverage, observed | SD of z, Fisher | coverage, Fisher |
|---|---|---|---|---|---|---|---|
| `f` | 0.062 | −0.005 ± 0.006 | 0.987 | 0.97 | 89/93 (95.7%) | 0.98 | 91/93 (97.8%) |
| `k` | 0.054 | +0.013 ± 0.005 | 0.991 | 0.96 | 88/93 (94.6%) | 0.97 | 88/93 (94.6%) |
| γ | 0.028 | +0.001 ± 0.003 | 0.969 | 1.09 | 87/93 (93.5%) | 1.08 | 88/93 (94.6%) |
| `BOUND` | 0.045 | +0.002 ± 0.005 | 0.988 | 1.18 | 86/93 (92.5%) | 1.18 | 85/93 (91.4%) |
| `T0` (s) | 0.040 | +0.003 ± 0.004 | 0.946 | 1.14 | 83/93 (89.2%) | 1.10 | 84/93 (90.3%) |

- **L1: all five are recovered together.** r is 0.946 to 0.991, and four of the five biases
  are within 2 SE of zero. `k` is the exception: +0.013 ± 0.005, 2.45 SE, small against its
  range (0.2 to 1.5) but detectable. A likely source, not tested, is the rounding the fit
  does not see.
- **γ is measured to about ±0.03** (RMSE 0.028), continuously rather than on a grid.
- **L2 does not hold, on one number.** With observed-information SEs, every SD of z is
  inside 0.8 to 1.25 and four coverages are inside 90 to 98%, but `T0`'s is 89.2% (83 of 93):
  its error bars are slightly too narrow.
- **L3 holds.** With Fisher-information SEs, every SD of z is 0.97 to 1.18 and every coverage
  90.3 to 97.8%.
- **L4.** The correlation of γ with `f` in the inverse Fisher information has a median of
  −0.73 (5th to 95th percentile −0.88 to −0.47; −0.75 from the observed information): a
  higher γ and a lower `f` partly trade off, which the standard errors already carry.
- **Seven fits sat at a parameter bound** and were left out of L2 and L3, as fixed before the
  run (they count in L1). Six had a true `T0` of 0.06 s or less and were fitted at 0. One had
  γ fitted at 0.5 against a true 0.61: a person with `f` 0.26, whose decisions carry little
  value signal.
- **The current way of fitting does far worse on the same data.** With γ held at 0.9 and
  `BOUND` at 1.5, `f` has RMSE 0.469 and bias −0.274 ± 0.038 (all five free: 0.062), and `k`
  RMSE 0.262 and bias +0.098 ± 0.024 (all free: 0.054).
- **The finite-difference step does not matter**: the median ratio of γ's SE at half the
  step to its SE at the step is 0.999.

#### Profile-likelihood intervals

*2026-10-28 · `python -m experiments.lhc_profile`*

The standard errors above give symmetric intervals, and none at all for the 7 fits at a
parameter bound. A profile-likelihood interval needs neither: for each parameter it is every
value whose profile (−log L with the other four re-fitted) is within 1.92 of the minimum,
clipped to the parameter's range, so a fit at `T0` = 0 gets [0, upper]. The data, likelihood
and estimates are the ones above. The profile was walked outward in steps of 0.4 observed
SEs, the other four re-fitted by L-BFGS-B at each step, and the 1.92 crossing placed by
linear interpolation.

Claims fixed before the run:

- **Q1**: for every parameter, the profile intervals contain the truth in 90 to 98% of all
  100 fits, those at a bound included.
- **Q2**: `T0`'s contain it in at least 90% of the 93 fits away from a bound.

| | coverage, all 100 | coverage, 93 away from a bound | observed-information (Wald), the same 93 | median width | Wald width |
|---|---|---|---|---|---|
| `f` | 97.0% | 96.8% | 95.7% | 0.233 | 0.237 |
| `k` | 95.0% | 94.6% | 94.6% | 0.184 | 0.184 |
| γ | 93.0% | 92.5% | 93.5% | 0.059 | 0.058 |
| `BOUND` | 93.0% | 92.5% | 92.5% | 0.141 | 0.142 |
| `T0` (s) | 91.0% | 90.3% | 89.2% | 0.114 | 0.125 |

- **Q1 and Q2 hold.** Every coverage over all 100 fits is 91 to 97%, and `T0`'s over the 93
  is 90.3%, against 89.2% for its Wald intervals. No profile point fell below an estimate's
  −log L, so every fit was at its maximum.
- **All 7 fits at a bound are covered**, with intervals that run from the bound, as they
  should (the 6 at `T0` = 0 and the one at γ = 0.5).
- **Away from a bound the two kinds of interval are almost the same**, in coverage and in
  width: the median widths (profile over all 100, Wald over the 93) are within 2% of each
  other, except `T0`'s, 9% narrower by profile. The likelihood is close to quadratic there,
  so the observed-information SEs were not the problem; leaving out the fits at a bound was.

#### From less data, alone and pooled

*2026-10-28 · `python -m experiments.lhc_size`*

A real person may give far fewer than 722 decisions. The same 100 histories were refitted
from their first N start decisions, N = 50, 100, 200 and 300, each with the same share of
its redo decisions. The histories store starts and redos in order but not their times, so
the first round(N / 300 × redos) redos stand in for those made before the N-th start. Each
cut is fitted two ways:

- **Alone**: maximum likelihood, as above.
- **Pooled**: empirical Bayes. The 100 people are taken as normal on an unbounded scale
  (log `f`, log `k`, logit of γ in (0.5, 0.99), log `BOUND`, logit of `T0` in (0, 0.5)).
  The population's mean and covariance are fitted by expectation-maximization with a
  Laplace approximation (each person's MAP and inverse Hessian, then the population's
  moments; Huys et al., 2011), run until the mean moves less than 0.001 (5 to 8 rounds).
  The pooled 95% interval is the MAP ± 1.96 posterior SD on that scale, mapped back. The
  people were drawn uniformly from a box, so the normal population is an approximation, as
  it would be for real people.

Claims fixed before the run, at N = 100, paired over people:

- **H1**: pooled squared error in `f` is below alone beyond 2 SE.
- **H2**: the same for `k`.
- **H3**: the pooled intervals contain the truth in 90 to 98% of people for every
  parameter.

RMSE:

| N starts (decisions) | `f` alone / pooled | `k` alone / pooled | γ alone / pooled | `BOUND` alone / pooled | `T0` alone / pooled |
|---|---|---|---|---|---|
| 50 (120) | 0.159 / 0.147 | 0.166 / 0.150 | 0.080 / 0.058 | 0.105 / 0.093 | 0.098 / 0.075 |
| 100 (241) | 0.097 / 0.091 | 0.100 / 0.095 | 0.054 / 0.040 | 0.078 / 0.071 | 0.067 / 0.059 |
| 200 (482) | 0.071 / 0.068 | 0.066 / 0.065 | 0.035 / 0.026 | 0.052 / 0.050 | 0.046 / 0.043 |
| 300 (722) | 0.062 / 0.060 | 0.054 / 0.054 | 0.028 / 0.022 | 0.045 / 0.044 | 0.040 / 0.038 |

Pooled coverage:

| N starts | `f` | `k` | γ | `BOUND` | `T0` |
|---|---|---|---|---|---|
| 50 | 87% | 88% | 90% | 90% | 86% |
| 100 | 93% | 98% | 92% | 88% | 87% |
| 200 | 96% | 96% | 95% | 94% | 86% |
| 300 | 96% | 90% | 95% | 93% | 85% |

- **Alone, the fit degrades gracefully.** From 100 start decisions (241 with their redos),
  `f` and `k` are measured to RMSE 0.10 and γ to 0.05. At 300 the fits reproduce the
  full-data recovery exactly (0.062, 0.054, 0.028, 0.045, 0.040).
- **H1 and H2 do not hold.** At N = 100, pooling lowers squared error in `f` by
  0.0012 ± 0.0009 (1.3 SE) and in `k` by 0.0011 ± 0.0006 (1.8 SE). It helps where a parameter
  is measured worst: γ beyond 2 SE at every N up to 200 (−0.0013 ± 0.0005 at 100), the bound
  and `T0` beyond 2 SE at 50 and 100, and `k` at 50 (−0.0051 ± 0.0025, 2.0 SE).
- **H3 does not hold.** At N = 100 the pooled intervals for the bound (88%) and `T0` (87%) run
  narrow, and `T0`'s stay at 85 to 87% at every N: on the logit scale near `T0` = 0 the
  Laplace approximation is poor. `f`, `k` and γ are inside 90 to 98% from N = 100 on.
- So pooling is worth having for γ, the bound and `T0` when data are few, but not for `f` and
  `k`. Its `T0` intervals should not be used; the profile intervals above are honest.

### The same with γ, the bound and `T0` free (from "How value and cost together decide what can be measured")

**With γ, the bound and `T0` free as well** (2026-10-28,
`python -m experiments.precision_full`). The same quantity, computed from the 100 saved
histories of the five-parameter recovery ("The bound can be fitted") with the Fisher
information at the truth from the closed-form likelihood. Each person has 300 start
decisions plus their redo decisions (434 median, 89 to 578), settings chosen by
`InfoController`, and γ, `BOUND` and `T0` vary across people, so this is not the design of
the table above. Medians, with the 5th to 95th percentiles in brackets, over the 100
people; no claim was fixed in advance:

| decisions in the data | free | SD of f | SD of k | SD of γ |
|---|---|---|---|---|
| start decisions | `f`, `k` | 0.055 [0.037, 0.078] | 0.285 [0.191, 0.576] | |
| start decisions | all five | 0.071 [0.044, 0.099] | **0.610** [0.438, 0.863] | 0.038 [0.004, 0.150] |
| starts and redos | `f`, `k` | 0.035 [0.018, 0.060] | 0.038 [0.021, 0.076] | |
| starts and redos | all five | 0.059 [0.041, 0.086] | **0.048** [0.024, 0.100] | 0.015 [0.004, 0.069] |

- With all five parameters free, start decisions alone hardly measure `k`. Freeing γ, the
  bound and `T0` doubles the SD of `k` from starts alone (×2.16, median), but raises it only
  18% once redos are in the data.
- With five parameters free, redos cut the SD of `k` about thirteenfold (0.610 to 0.048),
  not fourfold.
- The five-free SDs with redos agree with what the recovery measured. Their root mean square
  over the 100 people is 0.063 for `f`, 0.058 for `k` and 0.034 for γ, against RMSEs of
  0.062, 0.054 and 0.028.
- γ's SD is largest for people with a low γ (correlation −0.61 with the true γ).

### `T0` near zero (from "Known limitations")

- **`T0` near zero.** The non-decision time is bounded to [0, 0.5] s when fitted. Below that
  bound only the 2% lapse mixture gives a fast decision any density, so a person whose
  non-decision time exceeds their own fastest decision cannot be fitted, and the bound has
  to move with the data. With few decisions, a fitted `T0` of 0 cannot be told apart from a
  small positive value. In the five-parameter recovery, 6 of the 16 people whose true `T0`
  was 0.06 s or less were fitted at 0, and no one with a larger `T0` was. `T0`'s standard
  errors from the observed information run slightly narrow (89.2% coverage where 95% is
  nominal) and give no interval at all for a fit at 0. Profile-likelihood intervals cover
  the truth in 91% of all 100 fits, those at 0 included ("Profile-likelihood intervals",
  under "The bound can be fitted"), so they are the ones to report.

### Measuring against planning for reward

The reward controller's evaluation under the decision rule (8 seeds, five people, two of
them defined by the retired reaction terms) is in `RETIRED.md` (V2). It has not been
repeated under the current model. The comparison that has been is below.

#### Measuring costs no detectable reward

*2026-10-25 · `python -m experiments.controllers`, which prints this table, the paired
tests, "Over time" and "What measuring costs, block by block"; it fits every arm at 100,
200 and 300 ticks*

Six ways of choosing settings were run on the same 32 simulated people: the grid × 2 seeds.
Each run lasted 300 ticks, on the question-type task with skips on, and the controllers
never saw the true `f` and `k`. γ = 0.9, `ACHIEVEMENT_SCALE = 4`, continuing bootstrap,
`T_DUR = 7.0`. The six:

- **fixed default**: the default setting throughout;
- **random**: a random setting every 25 start decisions, from the 84 scheduled-review
  settings, and **random over 96**: the same over all 96, redo-prompt settings included;
- **for reward, 84 settings**: reward planning over the 84 scheduled-review settings (the
  app's controller until 2026-10-11);
- **for reward, 96 settings**: reward planning over all 96;
- **for information**: `InfoController` over all 96 (the app's controller until 2026-10-29).

Pass conditions, fixed before the run and paired on person and seed at the end of the run:

- **P1**: squared error in `k`, measuring − reward planning (96 settings), is below zero
  beyond 2 SE, and squared error in `f` is not above zero beyond 2 SE;
- **P2**: reward, measuring − fixed default, is above zero beyond 2 SE.

The four arms that do not choose at random:

| how settings were chosen | f RMSE | k RMSE | total reward | P(start next set) | start decisions | ticks away | redo settings chosen |
|---|---|---|---|---|---|---|---|
| fixed default | 0.149 | 0.724 | 55.3 | 0.80 | 182 | 39% | 0% |
| for reward, 84 scheduled-review settings (the app's controller until 2026-10-11) | 0.102 | 0.663 | 136.2 | 0.85 | 216 | 28% | 0% |
| for reward, all 96 settings | **0.074** | 0.508 | 132.8 | 0.85 | 212 | 29% | 31% |
| for information, all 96 (`InfoController`) | 0.091 | **0.156** | **136.7** | 0.85 | 209 | 30% | 99% |

Paired differences over the 32 people:

- **P1 does not pass.** Squared error in `k`, measuring − reward planning (96 settings), was
  −0.234 ± 0.140: in measuring's favour, but 1.7 SE, short of the 2 SE fixed before the run.
  For `f` it was +0.003 ± 0.004, undetermined, so `f` is not worse. Against the app's
  previous controller (84 settings) the `k` gain is beyond 2 SE: −0.415 ± 0.154 (2.7 SE).
- **P2 passes.** Reward, measuring − fixed default: +81.4 ± 9.4.
- **Over the whole run, measuring cost no detectable reward.** Measuring − reward planning:
  +3.9 ± 10.7, and measuring − previous controller: +0.5 ± 11.5, both undetermined. Block by
  block it costs reward early and repays it late (below).
- **Giving the reward controller redo prompts measured `k` better.** 96 − 84 settings: `k`
  squared error −0.181 ± 0.087 (2.1 SE); reward −3.4 ± 4.2, undetermined. It used redo
  prompts on 31% of updates (32 redo decisions per person, against 302 for measuring).
- **Reward planning leaves `k` poorly identified.** At 0.51 to 0.66 RMSE, `k` is not much
  better than with the fixed default (0.72). `k` came out below 0.05 for 3 of 32 people
  under the previous controller and 2 under the 96-setting one, with true `k` 0.2 or 0.6.
  None did under measuring. That fits the reason the measuring controller exists: reward
  planning settles on a setting, so cost stops varying. The spread of cost in "Over time"
  bears it out: 0.023 and 0.049 under reward planning at 300 ticks, against 0.282 under
  measuring.

#### It found the redo prompts on its own

The redo decision is where cost varies most (`0.15 · min(1/p, 8)`, about 4× across
difficulties), and `InfoController` chose a redo-prompt setting on 99% of its updates.
Random choice over the same 96 settings picked one 14% of the time and saw about 2 redo
prompts per person.

#### Over time

The same people and seeds, fitted at 100, 200 and 300 ticks on everything recorded by then.
The spread of cost is the standard deviation of cost across those decisions.

| how settings were chosen | k RMSE at 100 / 200 / 300 | f RMSE at 100 / 200 / 300 | sd of cost at 300 | decisions in the fit at 100 / 200 / 300 |
|---|---|---|---|---|
| fixed default | 1.035 / 0.956 / 0.724 | 0.196 / 0.171 / 0.149 | 0.012 | 68 / 132 / 182 |
| random every 25 start decisions, 84 settings | 0.888 / 0.841 / 0.807 | 0.203 / 0.188 / 0.185 | 0.029 | 54 / 106 / 143 |
| for reward, 84 settings | 0.975 / 0.795 / 0.663 | 0.148 / 0.117 / 0.102 | 0.023 | 70 / 148 / 216 |
| for reward, 96 settings | 0.525 / 0.584 / 0.508 | 0.101 / 0.089 / 0.074 | 0.049 | 88 / 172 / 244 |
| for information (`InfoController`) | **0.193 / 0.180 / 0.156** | 0.103 / 0.091 / 0.091 | **0.282** | 149 / 333 / 512 |

Choosing for information measures `k` better at 100 ticks than every other way does at 300,
and it collects data in which cost varies 6 to 12 times as much as under reward planning.
It does not measure `f` better: reward planning over 96 settings is ahead at every
checkpoint. Random settings measure `k` worst by the end, and they also collect the fewest
decisions (143 in 300 ticks): people under them were away 52% of the time, against 28 to
39% under the other ways.

**The RMSEs are dominated by people who give few decisions.** In 300 ticks, 4 to 14 of the
32 people per arm gave fewer than 100 decisions in the fit, and their `k` estimates run to
the bounds (2 to 5 per arm reached 3.0, none under measuring). Among the rest (described,
not claimed), `k` RMSE is 0.046 under measuring, 0.258 and 0.341 under reward planning (96
and 84 settings), 0.327 under random settings and 0.632 at the fixed default. In the paired
tests above, the three worst people carry 80% of reward planning's squared error in `k` and
84% of measuring's, which is why those tests are noisy.

#### What measuring costs, block by block

The same runs (the five arms below × 32 people, 160 runs), with reward and start decisions
recorded at 100, 200 and 300 ticks. No claims were fixed before this run, so these are
descriptive.

| how settings were chosen | reward, ticks 1-100 / 101-200 / 201-300 | P(start), the same blocks |
|---|---|---|
| fixed default | 32.5 / 14.5 / 8.3 | 0.80 / 0.83 / 0.76 |
| random every 25 start decisions, 84 settings | 35.6 / 13.2 / 5.4 | 0.76 / 0.74 / 0.66 |
| for reward, 84 settings | 56.8 / 50.7 / 28.8 | 0.83 / 0.87 / 0.83 |
| for reward, 96 settings | 55.8 / 47.0 / 30.0 | 0.82 / 0.88 / 0.82 |
| for information (`InfoController`) | 43.4 / 47.1 / 46.2 | 0.83 / 0.85 / 0.87 |

Paired differences, information − reward planning (84 / 96 settings):

- **Ticks 1-100:** reward −13.3 ± 3.4 / −12.4 ± 3.4, both beyond 2 SE. P(start)
  −0.004 ± 0.026 / +0.004 ± 0.026, both undetermined.
- **101-200:** reward −3.6 ± 6.1 / +0.1 ± 5.5; P(start) −0.023 ± 0.024 / −0.016 ± 0.024. All
  undetermined.
- **201-300:** reward +17.4 ± 6.8 / +16.3 ± 7.2, both beyond 2 SE. P(start)
  +0.024 ± 0.029 / +0.028 ± 0.035, both undetermined.

So measuring costs about 13 reward in the first 100 ticks and earns about 17 more in the
last 100, where the reward planners' reward falls off and measuring's holds. The totals over
300 ticks hide this by netting the two. P(start) differs detectably in no block.

#### Intervals

*Added 2026-10-28, after the results were known; descriptive, beside the 2 SE rule ·
`python -m experiments.intervals`*

A bootstrap over the 32 people: people drawn with replacement, each person's arms kept
together so the pairing holds, and each arm's RMSE, mean reward and mean P(start)
recomputed on the resample. 10,000 resamples from a generator seeded at 0, 95% percentile
intervals of the difference. Information minus each other way:

| | default | random | reward, 84 | reward, 96 |
|---|---|---|---|---|
| k RMSE, 100 ticks | −0.84 [−1.07, −0.61] | −0.70 [−0.84, −0.54] | −0.78 [−0.97, −0.58] | −0.33 [−0.50, −0.15] |
| k RMSE, 300 ticks | −0.57 [−0.72, −0.42] | −0.65 [−0.86, −0.44] | −0.51 [−0.72, −0.29] | −0.35 [−0.62, −0.07] |
| f RMSE, 300 ticks | −0.06 [−0.11, −0.02] | −0.09 [−0.18, −0.01] | −0.01 [−0.06, +0.02] | +0.02 [−0.03, +0.07] |
| total reward | +81 [+63, +99] | +83 [+63, +101] | +0.5 [−22, +23] | +3.9 [−16, +25] |
| P(start) | +0.045 [+0.004, +0.085] | +0.091 [+0.056, +0.128] | +0.001 [−0.037, +0.037] | +0.002 [−0.044, +0.041] |

Against reward planning, P(start) is within about ±0.04 and total reward within about ±23:
measuring costs no engagement that these 32 people can detect at that resolution.


### Four controllers, all five parameters fitted (2026-10-29)

*`python -m experiments.controller_full --arms random_return,engage,info_fkg` · paper
Figure 8 (`fig8lhc`)*

Four ways of choosing settings on the 128 people of "Planning with fitted γ and bound" (a
Latin hypercube over `f`, `k`, γ, `BOUND` and `T0`), each person's data fitted with all
five free.

- **Fixed default**: the default setting throughout (the runs of the baselines below,
  reused).
- **Random**: a random setting at the start, and again each time the person comes back
  after stopping, applied before the set they come back to.
- **Engagement maximizer** (`EngagementController`): the setting whose 50-tick rollouts
  keep the person in the task for the largest share of ticks. A stop costs every tick
  until they come back, so this rewards both starting the next set and returning.
- **Information planning** (`FkgInfoController`): the rise in log det of the information
  about `f`, `k` and γ, with `BOUND` and `T0` as nuisances (Ds-optimal), and
  `InfoController`'s safety floor.

Both planners fit, draw and roll out all five parameters as `FullInfoController` does, plan
every 25 start decisions, and roll every setting out on the same seed per draw. The three
that choose have the same 384 settings (`END_SETTINGS`, below). 300 ticks; α 0.05;
cold-start cost 0.6; `ACHIEVEMENT_SCALE = 4`, continuing bootstrap, `T_DUR = 7.0`. People 0
to 89 ran on the server and 90 to 127 on the Mac. Three Mac tasks that had started while
V5 code was on disk were re-run under V4 (`runs_mac_four_[bcd].csv`); 19 others re-run as
a check reproduced exactly.

Claims fixed before the run, paired at 300 ticks: **H1**, squared error in γ, information
− engagement, below zero beyond 2 SE; **H2**, the same for `k`; **H3**, squared error in
`f`, information − engagement, not above zero beyond 2 SE; **H4**, the share of ticks in the
task, engagement − fixed default, above zero beyond 2 SE.

| how settings were chosen | f RMSE at 100 / 200 / 300 | k RMSE at 100 / 200 / 300 | γ RMSE at 300 | ticks in the task | P(start) | start decisions | total reward | feedback shown | questions per set | target |
|---|---|---|---|---|---|---|---|---|---|---|
| fixed default | 0.400 / 0.388 / 0.305 | 0.954 / 0.987 / 0.868 | 0.119 | 41% | 0.73 | 123 | 45.1 | 100% | 4 | 75% |
| random | 0.387 / 0.314 / 0.239 | 0.706 / 0.639 / 0.609 | 0.111 | 30% | 0.69 | 91 | 49.4 | 50% | 4.9 | 53% |
| engagement | 0.260 / 0.186 / 0.173 | 0.704 / 0.625 / 0.579 | 0.090 | **58%** | **0.84** | **173** | 52.7 | 61% | 2.5 | 68% |
| information | 0.325 / 0.242 / **0.160** | **0.368 / 0.318 / 0.201** | 0.094 | 28% | 0.71 | 83 | 82.4 | 10% | 6.3 | 42% |

- **H2, H3 and H4 hold.** Squared error in `k`, information − engagement: −0.225 ± 0.053;
  in `f`: −0.003 ± 0.009. Time in the task, engagement − fixed default: +16.8 ± 1.7 points.
  Among people with at least 100 decisions in the fit, `k` RMSE is 0.112 under information
  planning, against 0.34 to 0.78 under the others.
- **H1 does not hold.** Squared error in γ, information − engagement: −0.001 ± 0.002. No
  arm measures γ across the 128 people better than guessing the middle of its range
  (RMSE 0.107).
- **γ is measured where a person gives start decisions, and not otherwise.** γ RMSE at
  300 ticks by the start decisions a person gave (people in each group):

  | start decisions | fewer than 50 | 50 to 99 | 100 to 199 | 200 or more |
  |---|---|---|---|---|
  | fixed default | 0.177 (42) | 0.109 (19) | 0.105 (34) | 0.028 (33) |
  | random | 0.151 (65) | 0.104 (17) | 0.032 (23) | 0.009 (23) |
  | engagement | 0.163 (36) | 0.120 (5) | 0.051 (17) | 0.025 (70) |
  | information | 0.129 (70) | 0.048 (11) | 0.018 (26) | 0.006 (21) |

  At the same number of start decisions, information planning measures γ best, as it is
  built to. But it keeps people out of the task, so 70 of its 128 people gave fewer than
  50, where nothing measures γ. The engagement maximizer gave 70 people 200 or more. For γ,
  keeping a person in the task is most of measuring them.
- **What information planning costs** (95% t intervals over people). Against the
  engagement maximizer: 30.2 points less time in the task [25.1, 35.3], P(start) −0.133
  [−0.162, −0.103], 91 fewer start decisions [75, 106], and 29.6 more reward [16.1, 43.2],
  from harder questions (a 42% target against 68%). Against the fixed default: 13.4 points
  less time in the task [10.0, 16.8], with P(start) −0.022 [−0.052, +0.007].
- **What each chose.** Information planning hid feedback before 90% of start decisions and
  gave 180 end-of-set redo decisions per person, in sets of 6.3 questions. The engagement
  maximizer chose short sets (2.5 questions; 2.1 for people with `k` up to 0.6, 2.8 above
  1.0), easier questions, and feedback shown before 61% of start decisions.

#### The app's InfoController and reward planning, on the same people

*`python -m experiments.controller_full --arms info_end,random_end,reward_end`*

"Measuring against planning for reward" gave every simulated person γ 0.9 and `BOUND` 1.5,
the values both planners and their fits assume, and fitted only `f` and `k`. Here the same
two planners, `InfoController` and reward planning, choose for the 128 people above, and
every arm's data are fitted with all five free. Both still plan with γ at 0.9 and `BOUND`
at 1.5.

- **Settings.** Every arm that chooses has the same 384 (`END_SETTINGS`): the 84
  scheduled-review settings; redo prompts mid-set with feedback shown, or at the end of the
  set with feedback hidden, each redo's outcome then shown as in the app; each at 2, 4, 6
  or 8 questions per set. So every redo-prompt setting yields redo decisions. (The 96
  settings of `InfoController` include six with redo prompts and feedback hidden, which
  never offer a redo; `RETIRED.md`.)
- **Arms**, paired on person and seed: the fixed default (the default setting, 4 per set);
  a random setting every 25 start decisions; reward planning; and `InfoController`. Both
  planners hold γ at 0.9 and `BOUND` at 1.5.
- 300 ticks; α 0.05; cold-start cost 0.6; `ACHIEVEMENT_SCALE = 4`, continuing bootstrap,
  `T_DUR = 7.0`. All five parameters fitted by maximum likelihood at 100, 200 and 300 ticks.
  The fit's shadow learners take an end-of-set redo's reward as the person does
  (`GridShadow._extra_question`; at the person's own γ the shadow matches the person
  exactly).
- People 0 to 89 ran on the server and 90 to 127 on the Mac. The server rebooted after 200
  of its 270 runs; the 70 missing were re-run on both (`runs_*_end*.csv`; tasks are seeded
  per person, so a re-run is the same run).

Claims fixed before the run, paired at 300 ticks: **K1**, squared error in `k`,
information − reward planning, below zero beyond 2 SE; **K2**, the same against the fixed
default; **K3**, squared error in `f`, information − reward planning, not above zero
beyond 2 SE; **K4**, P(start), information − reward planning, not below zero beyond 2 SE.

| how settings were chosen | f RMSE at 100 / 200 / 300 | k RMSE at 100 / 200 / 300 | γ RMSE at 300 | P(start) | total reward | ticks away | start decisions |
|---|---|---|---|---|---|---|---|
| fixed default | 0.400 / 0.388 / 0.305 | 0.954 / 0.987 / 0.868 | 0.119 | 0.73 | 45.1 | 59% | 123 |
| random | 0.360 / 0.307 / 0.407 | 1.002 / 0.836 / 0.796 | 0.127 | 0.66 | 36.3 | 77% | 69 |
| for reward | 0.362 / 0.284 / 0.262 | 0.871 / 0.745 / 0.712 | 0.107 | 0.71 | 147.2 | 66% | 103 |
| for information (`InfoController`) | 0.323 / 0.358 / 0.194 | **0.482 / 0.405 / 0.336** | 0.107 | 0.70 | 71.4 | 75% | 75 |

- **All four claims hold.** Squared error in `k`, information − reward planning:
  −0.379 ± 0.092; − fixed default: −0.621 ± 0.101. `f`: −0.029 ± 0.012 against reward
  planning, so `f` is measured no worse (better, beyond 2 SE). P(start) −0.010
  [−0.033, +0.014].
- **Choosing for information measures `k` better at 100 ticks than any other way does at
  300.** The median |`k` error| at 300 ticks is 0.067, against 0.29 to 0.57 for the others,
  and among people with at least 100 decisions in the fit (39 to 70 per arm) `k` RMSE is
  0.098 against 0.39 to 0.78. γ is measured the same under every arm.
- **It hides feedback and redoes misses at the end of the set.** Only 13% of its start
  decisions followed a set with feedback shown (reward planning 90%), and it gave 160
  end-of-set redo decisions per person (5 to 6 under the other two). It aimed at a 36%
  chance of a right answer (reward planning 56%) and chose 6.0 questions per set on average
  (reward planning 7.4).
- **The cost is in time away, not in starting** (descriptive, 95% t intervals over people).
  Against reward planning, people were away 9.2 points more of the 300 ticks [+5.4, +13.0],
  made 28 fewer start decisions [16, 39] and earned 76 less reward [55, 97], although each
  start decision went the same way. Against the fixed default they started slightly less
  often (−0.028 [−0.055, −0.001]) and were away 16 points more; against random choice they
  started more often (+0.040 [+0.012, +0.069]).

### Planning with fitted γ and bound (2026-10-28)

Every comparison above gave the simulated people γ 0.9 and `BOUND` 1.5, the values
`InfoController` and its fit assume. `FullInfoController` (`experiments/controller_full.py`)
plans without that assumption: it fits all five parameters, rolls each posterior draw out
with its own γ and bound, and scores settings by the information about all five.

<details>
<summary>How <code>FullInfoController</code> works</summary>

- **Estimate.** It fits `f`, `k`, γ, `BOUND` and `T0` together by MAP with the closed-form
  likelihood. Value at any γ comes from shadow TD learners replaying the person's rewards
  (as in the five-parameter recovery). The prior is independent normals, `f` and `k`
  0.8 ± 0.5, γ 0.85 ± 0.1, `BOUND` 1.5 ± 0.3, `T0` 0.2 ± 0.15 s, and the posterior is
  Laplace.
- **Rollouts.** Each of its 6 posterior draws is rolled out with its own γ (the nearest
  shadow learner's value weights) and its own bound. Rollout decisions are drawn from the
  closed-form likelihood, so a new bound costs no Fokker-Planck solve.
- **Score.** The rise in log det of the Fisher information about all five parameters. A
  decision's information is Jᵀ I(μ, BOUND, T0) J, with J's rows (v, −c, f·∂v/∂γ, 0, 0),
  (0, 0, 0, 1, 0) and (0, 0, 0, 0, 1), and I(μ, BOUND, T0) from the closed-form likelihood by
  central differences.
- The candidates, the rollout length, the safety floor and the schedule are
  `InfoController`'s.

</details>

*`python -m experiments.controller_full`*

128 people from a seeded Latin hypercube over the ranges of the five-parameter recovery (a
different seed). Each plays the app's task for 300 ticks twice on the same seed, once under
each controller. α 0.05 for everyone; cold-start cost 0.6; `ACHIEVEMENT_SCALE = 4`,
continuing bootstrap, `T_DUR = 7.0`. The data each arm recorded by 100, 200 and 300 ticks
are fitted the same way, all five parameters by maximum likelihood. The number of people
was raised from 48 to 128 after a timing test of one person and before any result was read.

Claims fixed before the run, paired at 300 ticks:

- **F1**: squared error in `k`, full − current, is below zero beyond 2 SE;
- **F2**: the same for `f`; **F3**: the same for γ;
- **F4**: P(start), full − current, is not below zero beyond 2 SE.

| RMSE at 100 / 200 / 300 ticks | app's controller | all five parameters |
|---|---|---|
| `f` | 0.402 / 0.213 / 0.214 | 0.312 / 0.201 / 0.202 |
| `k` | 0.468 / 0.291 / 0.259 | 0.353 / 0.341 / 0.299 |
| γ | 0.142 / 0.120 / 0.115 | 0.125 / 0.112 / 0.118 |
| `BOUND` | 0.230 / 0.160 / 0.154 | 0.199 / 0.157 / 0.131 |
| `T0` (s) | 0.123 / 0.107 / 0.111 | 0.128 / 0.129 / 0.109 |

- **F1, F2 and F3 do not hold.** At 300 ticks, squared error full − current was
  +0.022 ± 0.020 for `k`, −0.005 ± 0.017 for `f` and +0.002 ± 0.003 for γ. The median
  absolute errors are nearly equal (app's controller / full: `k` 0.066 / 0.069, `f`
  0.074 / 0.084), and the paired median difference in squared error is 0 for every
  parameter. At 100 ticks the full controller was ahead for `f` (−0.072 ± 0.035) and `k`
  (−0.097 ± 0.044), but no claim was fixed there, and the lead is gone by 200.
- **F4 holds, and the full controller kept people engaged better** (descriptive): P(start)
  +0.015 ± 0.013, total reward +11.6 ± 3.3 (77.0 against 65.3), share of ticks away
  −4.3 ± 1.3 points, and +13.0 start decisions [+5.5, +20.5]. It aimed easier: a mean
  target of 43% right against 37%.
- **More data, no better estimates.** The full controller's people gave more decisions (193
  against 144 at the median by 300 ticks), yet its estimates were no better. Two likely
  reasons, both untested. Its score spreads the information it seeks over γ, `BOUND` and
  `T0` as well as `f` and `k`. And easier targets make the redo cost, `0.15 · min(1/p, 8)`,
  vary less.
- **It did not choose feedback by γ.** The controllers showed feedback before 99% (app's)
  and 98% (full) of start decisions, because the redo prompts they favour (97 and 95% of
  updates) are offered only with feedback on. The γ dependence of feedback ("Feedback by
  γ") never came into play.
- **The RMSEs here are far above the recovery's**, because 300 ticks give these people 105 to
  118 start decisions on average (they are away 61 to 65% of the time), not 300. As under
  "Measuring costs no detectable reward", a few people with very few decisions dominate.

### Feedback in blocks, with redos mid-set or at the end of the set (2026-10-28)

Both information controllers keep feedback on: redo prompts are what measure `k`, and with
feedback hidden a miss is never shown, so no redo is offered. Hiding feedback is also what
measures γ ("Feedback switched in blocks"). Two changes let a controller have both.
- **Blocks.** `BlockInfoController` (`experiments/feedback_blocks.py`) is `InfoController`
  with feedback on a schedule: shown for one plan's 25 start decisions, hidden for the
  next, alternating. Within a block it chooses among the settings with that block's
  feedback.
- **Redos at the end of the set** (`Simulation(end_redos=True)`, `controller.REDO_END`).
  With feedback hidden, the misses are shown with the score on the end-of-set screen, and
  each can be redone there. It is the same redo node at the set's last slot: value is the
  undiscounted slot share 1/4 plus the error the score just produced (the whole set's),
  and cost is `0.15 · min(1/p, 8)` as always. A redo taken there is an extra question: it
  can be given up on, a right answer is a correction and adds to total reward, it lands no
  reward on the value learner (the set's reward has been paid), and it adds to the next
  start's review load, as a redo does in the app. Off by default; no seeded output changes
  (`tests/test_end_redos.py`).

**Design** (`python -m experiments.feedback_blocks`). 128 people from a seeded Latin
hypercube over the five-parameter recovery's ranges, each playing the app's task for 300
ticks under three controllers, paired on seed:
- **current**: `InfoController` as the app ran it until 2026-10-29;
- **blocks**: `BlockInfoController` over the same 96 settings, so a hidden block's redo
  prompts ask nothing;
- **blocks_end**: the same, with the six hidden redo-prompt settings replaced by
  end-of-set ones.

The simulated person sees the score at the end of a hidden set, as a person in the app has
since 2026-10-28. α 0.05; `ACHIEVEMENT_SCALE = 4`, continuing bootstrap, `T_DUR = 7.0`. All five
parameters are fitted by maximum likelihood at 100, 200 and 300 ticks. Claims fixed before
the run, paired at 300 ticks:
- **E1**: squared error in `k`, blocks_end − blocks, below zero beyond 2 SE;
- **E2**: squared error in γ, blocks_end − current, below zero beyond 2 SE;
- **E3**: squared error in `k`, blocks_end − current, not above zero beyond 2 SE;
- **E4**: P(start), blocks_end − current, not below zero beyond 2 SE.

| RMSE at 100 / 200 / 300 ticks | current | blocks | blocks_end |
|---|---|---|---|
| `f` | 0.404 / 0.223 / 0.219 | 0.378 / 0.227 / 0.230 | 0.371 / 0.216 / 0.224 |
| `k` | 0.378 / 0.292 / 0.265 | 0.377 / 0.229 / 0.246 | 0.359 / 0.210 / 0.229 |
| γ | 0.116 / 0.115 / 0.097 | 0.121 / 0.094 / 0.104 | 0.117 / 0.092 / 0.102 |
| `BOUND` | 0.216 / 0.174 / 0.154 | 0.209 / 0.140 / 0.132 | 0.214 / 0.135 / 0.133 |
| `T0` (s) | 0.131 / 0.113 / 0.109 | 0.120 / 0.109 / 0.119 | 0.124 / 0.107 / 0.118 |

- **E1 does not hold, narrowly.** End-of-set redos brought the redo decisions back (151
  per person against 77 with blocks alone and 153 under current; 81 of the 151 at the end
  of the set), and squared error in `k` fell by 0.0080 ± 0.0044 (1.8 SE).
- **E2 does not hold.** γ was measured no better than under current (+0.0014 ± 0.0023).
  The schedule barely ran: in 300 ticks the median person made 54 to 62 start decisions, so
  about half never reached a second hidden block. The blocks experiment that sharpened γ
  had 300 start decisions and six hidden blocks per person.
- **E3 and E4 hold.** `k` was no worse than under current (−0.018 ± 0.024), and P(start)
  no lower (+0.011 ± 0.012).
- **Descriptive.** End-of-set redos cost some time in the task: 7.4 ± 4.2 fewer start
  decisions than current and 2.5 ± 1.4 points more time away. Blocks alone did not:
  +1.0 ± 4.0 start decisions, and +10.2 ± 3.1 reward. The correlation of value and cost
  stayed far from proportional (−0.43 to −0.51 over all decisions). End-of-set redos'
  value varies more than mid-set ones' (sd 0.40 against 0.07 in a check at a 45% target,
  where the carried error is the whole set's) and their cost a little less.

### A countdown on the redo prompt (2026-10-28)

Under time pressure people lower their response threshold. They wait for less evidence, so
they decide sooner and less consistently, and the striatum and pre-SMA carry the adjustment
(Forstmann et al., 2008). `temporal/model/pressure.py` adds that to the redo prompt:
- **The countdown.** A pressured prompt shows a countdown of 3 s (`REDO_DEADLINE`). Still
  open when it ends, it closes and the question is not redone.
- **The person's response.** Their bound on it is λ × `BOUND`, with λ
  (`UserParams.pressure`, 1 keeps the bound) a new parameter of the person: how much
  caution they give up when hurried.
- **What stays the same.** Their drift, `f · value − k · cost`, is unchanged: time pressure
  changes how much evidence they wait for, not what it says. So countdown decisions observe
  the same `f` and `k`, as in a speed-accuracy design.
- **Draws and the fit.** Draws come from the closed-form likelihood. A prompt that timed
  out is a censored decision in the fit, read at its own 3 s deadline
  (`fastlik.neg_log_likelihood` takes a bound and a deadline per decision). Off by
  default; no seeded output changes (`tests/test_pressure.py`).

**Design** (`python -m experiments.redo_pressure`). 64 people from a seeded Latin hypercube
over the five-parameter recovery's ranges and λ from 0.4 to 1.0. Each plays the app's task
under `InfoController` for 300 start decisions plus their redo decisions, twice on one
seed: with no countdown, and with the countdown on every redo prompt in alternate blocks
of 25 start decisions (the controller is not told). With no countdown, `f`, `k`, γ,
`BOUND` and `T0` are fitted; with it, λ as well. For comparison, the countdown data are
also fitted with λ held at 1: the countdown's deadline known, the person's response to it
not. Claims fixed before the run:
- **T1**: λ recovered with r ≥ 0.8 and RMSE ≤ 0.10;
- **T2**: squared error in `k`, countdown − none, not above zero beyond 2 SE;
- **T3**: squared error in `BOUND`, countdown − none, below zero beyond 2 SE.

| | RMSE, no countdown | RMSE, countdown in blocks | squared error, countdown − none | bias with λ ignored |
|---|---|---|---|---|
| `f` | 0.069 | 0.078 | +0.0014 ± 0.0015 | −8.4 ± 2.3% |
| `k` | 0.059 | 0.063 | +0.0005 ± 0.0012 | +1.8 ± 1.3% |
| γ | 0.030 | 0.024 | −0.0003 ± 0.0003 | +0.7 ± 0.5% |
| `BOUND` | 0.037 | 0.042 | +0.0003 ± 0.0004 | −8.6 ± 0.9% |
| `T0` (s) | 0.037 | 0.027 | **−0.0006 ± 0.0002** | −41.8 ± 5.5% |

- **T1 holds: how a person responds to time pressure can be measured.** λ was recovered
  with RMSE 0.036, bias +0.002 ± 0.005 and r 0.978. The largest error, 0.70 fitted as
  0.90, is a person who met one countdown prompt in the whole run; without them the RMSE is
  0.026. The median person met 228.
- **T2 holds**: the countdown cost `k` nothing detectable.
- **T3 does not hold**: the bound was measured no better (+0.0003 ± 0.0004). `T0` was
  measured better, beyond 2 SE (−0.0006 ± 0.0002), with no claim fixed for it.
- **Ignoring the person's response biases the fit.** With λ held at 1, `f` came out 8% low,
  the bound 9% low and `T0` 42% low, and −log L was worse by 41.7 at the median. A countdown
  in the app would need λ in the fit.
- **People who do not lower their bound lose their redos.** By true λ, the share of
  countdown prompts that timed out was 3% (λ 0.4 to 0.55), 13%, 23% and 37% (λ 0.85 to 1.0).
  The share that ended in a redo was 27%, 23%, 12% and 12%. A cautious person under a
  countdown corrects fewer misses, which in the simulator is how ability grows.

### Every parameter, every setting (2026-10-29)

*`python -m experiments.controller_all`*

`FullInfoController` ("Planning with fitted γ and bound") showed feedback before 98% of
start decisions. The redo prompts it favours need feedback on, and it had no countdown to
choose. `AllInfoController` (`experiments/controller_all.py`) plans with all six fitted
parameters and chooses feedback, where redos are offered and the countdown by the same
score, with nothing on a schedule.

<details>
<summary>How <code>AllInfoController</code> works</summary>

- **Parameters.** `f`, `k`, γ, `BOUND`, `T0` and λ, fitted together by MAP with the
  closed-form likelihood, drawn from the Laplace posterior for rollouts, and all six scored.
  λ's prior is 0.7 ± 0.2; the other five keep `FullInfoController`'s.
- **132 settings.** `InfoController`'s 84 scheduled-review settings, and redo prompts at
  each of the 6 targets, either mid-set with feedback shown or at the end of the set with
  it hidden. Each redo setting is untimed or has a 2, 3 or 5 s countdown
  (`Environment.countdown`).
- **Score.** The rise in log det of the information about all six parameters (D-optimal).
  A decision under a countdown is read at bound λ · `BOUND` and its own deadline, so it
  informs λ.
- The draws, the 25-tick rollouts, the safety floor and the schedule are
  `FullInfoController`'s. Unlike `AppController` ("The app's controller") it has no set
  length, score display or "repeats", and an end-of-set redo's outcome is not shown.

</details>

Setup:
- The 128 people and seeds of "Planning with fitted γ and bound", each also given a λ drawn
  uniformly from 0.4 to 1.0. Each plays the app's task for 300 ticks under
  `AllInfoController`.
- The comparison arms are that result's saved runs of the same people on the same seeds,
  under `InfoController` and `FullInfoController`. Neither offers a countdown, so λ plays
  no part in them. Two of those runs were re-run with today's code and matched.
- This arm's data are fitted at 100, 200 and 300 ticks, all six parameters by maximum
  likelihood.
- The simulated person sees an end-of-set score when feedback is hidden.
- α 0.05; `ACHIEVEMENT_SCALE = 4`, continuing bootstrap, `T_DUR = 7.0`.

Claims fixed before the run, paired at 300 ticks against `InfoController`:
- **A1**: squared error in γ is below zero beyond 2 SE;
- **A2**: squared error in `k` is not above zero beyond 2 SE;
- **A3**: P(start) is not below zero beyond 2 SE.

A second arm, Ds, was added after A1 to A3 were read. `DsInfoController` is
`AllInfoController` scored on `f`, `k` and γ only (Ds-optimal): it still fits, draws and
rolls out all six parameters, but scores a setting by the rise in log det of the Schur
complement of the information about `(f, k, γ)`, so measuring `BOUND`, `T0` or λ earns
nothing for its own sake. Same people, seeds and fits. Claims fixed before its run, paired
at 300 ticks:
- **D1**: squared error in `k`, Ds − all six, is below zero beyond 2 SE;
- **D2**: squared error in γ, Ds − `InfoController`, is below zero beyond 2 SE;
- **D3**: P(start), Ds − `InfoController`, is not below zero beyond 2 SE.

| RMSE at 100 / 200 / 300 ticks | `InfoController` | `FullInfoController` | `AllInfoController` | `DsInfoController` |
|---|---|---|---|---|
| `f` | 0.402 / 0.213 / 0.214 | 0.312 / 0.201 / 0.202 | 0.342 / 0.240 / 0.183 | 0.233 / 0.188 / 0.172 |
| `k` | 0.468 / 0.291 / 0.259 | 0.353 / 0.341 / 0.299 | 0.525 / 0.396 / 0.308 | 0.450 / 0.368 / 0.293 |
| γ | 0.142 / 0.120 / 0.115 | 0.125 / 0.112 / 0.118 | 0.119 / 0.107 / 0.095 | 0.133 / 0.113 / 0.099 |
| `BOUND` | 0.230 / 0.160 / 0.154 | 0.199 / 0.157 / 0.131 | 0.179 / 0.205 / 0.201 | 0.192 / 0.156 / 0.123 |
| `T0` (s) | 0.123 / 0.107 / 0.111 | 0.128 / 0.129 / 0.109 | 0.102 / 0.090 / 0.081 | 0.135 / 0.109 / 0.099 |
| λ | | | 0.123 / 0.114 / 0.085 | 0.377 / 0.328 / 0.294 |

- **A1 does not hold.** γ's RMSE fell from 0.115 to 0.095, but the paired difference in
  squared error, −0.0034 ± 0.0022, is 1.5 SE.
- **A2 and A3 hold**, A2 only by its margin: squared error in `k` was +0.0315 ± 0.0235
  higher, and P(start) changed by −0.007 ± 0.015.
- **It hides feedback.** Feedback was shown before 14% of start decisions, against 99%
  under `InfoController` and 98% under `FullInfoController`. It hid it more for people
  with a high γ: shown before 24% of starts at γ 0.6 to 0.7, and 5% at 0.9 to 0.97. Of a
  person's 171 redo decisions, 165 were at the end of the set and 115 under a countdown
  (76 at 5 s, 27 at 3 s, 12 at 2 s).
- **λ is measured** from those: r 0.90 and RMSE 0.085 over the 123 people with a fit (the
  true λ has SD 0.18), and r 0.95 and RMSE 0.059 for the 108 with 20 or more timed redos.
- **Not every parameter gains.** Against `InfoController`, `T0` was measured better
  (−0.0046 ± 0.0024, 1.9 SE) and `f` a little (−0.012 ± 0.013). `k` (above) and `BOUND`
  (+0.018 ± 0.014) were worse, neither beyond 2 SE. Two likely reasons, both untested. The
  score spreads its information over six parameters, so `k` gets a smaller share. And a
  timed redo measures λ · `BOUND`, so λ and the bound trade off.
- **Engagement held against `InfoController`, not against `FullInfoController`.** Against
  `InfoController`: time away +1.2 ± 1.0 points, start decisions −3.5 ± 2.9, total reward
  +17.8 ± 3.4. Against `FullInfoController`: 16.5 ± 3.4 fewer start decisions and 5.5 ± 1.1
  points more time away.

The Ds arm:
- **D1 and D2 do not hold; D3 holds.** Against all six, `k` changed by −0.011 ± 0.018. Against
  `InfoController`, γ by −0.0036 ± 0.0022 (1.6 SE) and P(start) by −0.010 ± 0.014.
- **So spreading the score over six parameters is not what cost `k`.** `k`'s RMSE was 0.293,
  still above `InfoController`'s 0.259, though no `k` difference between any two arms here
  reaches 2 SE. Every controller that plans with fitted γ and bound measured `k` a little
  worse than `InfoController`, with feedback shown (`FullInfoController`) or hidden.
- **It dropped most countdowns** (17 timed redos per person, against 115 under all six), so
  λ was measured only where it had them: RMSE 0.044 and r 0.97 for the 47 people with 20
  or more, 0.294 over all 121 fitted. `BOUND` was measured better than under all six
  (−0.017 ± 0.011) and is the best of the four arms (0.123).
- **It still hides feedback**, before 84% of start decisions (shown before 22% at γ 0.6 to
  0.7, 10% at 0.9 to 0.97), with 153 of 159 redos at the end of the set.
- **It cost some engagement.** Against `InfoController`: time away +3.2 ± 1.4 points and
  9.5 ± 4.2 fewer start decisions (both 2.3 SE, no claim fixed), total reward +5.3 ± 3.8.
  Against all six: total reward −12.5 ± 3.2.

### The person may not share the model's constants

*2026-10-25 · `python -m experiments.misspecification`*

The fit holds the discount factor γ at 0.9, the TD learning rate α at 0.05, `SIGMA` at 0.7
and `BOUND` at 1.5. Here each simulated person differs from the model in one of the four,
and the fit isn't told.

- **γ and α never enter the fit directly.** They set the person's learned value, and the app
  computes value with the defaults. To match that, a second TD learner at the defaults runs
  on the same rewards as the person, and the *analyst* fit uses its value; this is what real
  data would get. The *oracle* fit uses the person's own value instead, so the difference
  between the two is the cost of a wrong γ or α.
- **`SIGMA` and `BOUND` change only the person's own start, redo and give-up draws.** The
  controller's rollouts and every fit keep the pinned values.
- **Setup**: the app's (question types with Elo ratings, skips on, `InfoController` steering
  from the default setting), 300 start decisions plus their redo decisions per run. People
  (f, k) = (0.8, 0.8), (1.2, 0.4) and (0.6, 1.2), 5 seeds each, with the same seeds at every
  level.

Bias of the analyst fit, (estimate − true) / true, mean ± SE of 15 fits:

| person | bias in f | bias in k | bias in f / k | undecided |
|---|---|---|---|---|
| all defaults | +1 ± 1% | −1 ± 1% | +2 ± 1% | 6.2% |
| γ = 0.5 | −73 ± 1% | +29 ± 4% | −79 ± 1% | 8.6% |
| γ = 0.7 | −62 ± 1% | +16 ± 2% | −67 ± 1% | 8.3% |
| γ = 0.8 | −47 ± 1% | +3 ± 1% | −49 ± 1% | 8.2% |
| γ = 0.95 | +58 ± 1% | −4 ± 1% | +66 ± 2% | 6.7% |
| γ = 0.99 | +161 ± 2% | −7 ± 4% | +190 ± 13% | 6.6% |
| α = 0.01 | −34 ± 1% | −26 ± 4% | −5 ± 8% | 9.0% |
| α = 0.025 | −14 ± 1% | −10 ± 1% | −3 ± 2% | 7.5% |
| α = 0.1 | +6 ± 1% | +4 ± 1% | +2 ± 2% | 5.7% |
| α = 0.2 | +9 ± 1% | +10 ± 2% | −0 ± 2% | 5.7% |
| `SIGMA` = 0.5 | −2 ± 0% | −3 ± 1% | +1 ± 1% | 10.0% |
| `SIGMA` = 0.6 | −1 ± 1% | −1 ± 1% | +0 ± 1% | 9.0% |
| `SIGMA` = 0.85 | +1 ± 1% | +3 ± 2% | −2 ± 2% | 3.1% |
| `SIGMA` = 1.0 | +5 ± 1% | +6 ± 2% | −0 ± 2% | 1.3% |
| `BOUND` = 1.0 | +57 ± 2% | +71 ± 5% | −8 ± 2% | 0.5% |
| `BOUND` = 1.25 | +21 ± 1% | +22 ± 2% | −1 ± 2% | 3.0% |
| `BOUND` = 1.75 | −15 ± 0% | −15 ± 1% | −0 ± 1% | 10.2% |
| `BOUND` = 2.0 | −27 ± 0% | −28 ± 1% | +2 ± 1% | 14.6% |

**The accumulator's constants keep `f / k` close.** `BOUND` and `SIGMA` are constants of the
accumulator, and a wrong value for either changes `f` and `k` by about the same proportion.
A bound of 1.0 instead of 1.5 makes `f` come out 57% and `k` 71% too high, and `f / k` 8%
too low; from 1.25 to 2.0 the ratio stays within 2% of the truth. The share of undecided
decisions also changes with the bound, from 0.5% at 1.0 to 14.6% at 2.0, so that share can
check the pinned bound against real data. `SIGMA` has little effect: from 0.5 to 1.0, `f`
and `k` stay within 6% and their ratio within 2%, although the share of undecided decisions
falls from 10.0% to 1.3%.

**γ, a constant of the learner, has the largest effect.** It changes the value that goes
into the drift, and the ratio does not stay close. `f / k` comes out 49% too low at γ = 0.8
and 66% too high at 0.95. The oracle fit is within 2% at every γ, so the whole error comes
from computing value with γ = 0.9. A person who discounts more steeply than 0.9 looks less
sensitive to reward and more averse to effort than they are; a person who discounts less
looks much more sensitive to reward. This puts a size on the confound of `f` with the
discount factor ("Known limitations"). `k` is least precise at low γ (+29 ± 4% at 0.5),
where such a person starts the fewest sets (31% of start decisions, against 49% at the
defaults).

**A wrong learning rate moves `f` and `k` together**: −34% and −26% at α = 0.01, +9% and
+10% at 0.2. The ratio stays within 5% at every rate (−5 ± 8% at 0.01).

**On the single-`diff` task** (the same command; one learner, 1200 decisions, no redo
decisions), two constants push `k` toward 0. One is a high γ: at 0.95 `k` comes out
57 ± 8% too low and is fitted as 0 in some runs, and at 0.99 it is fitted as 0 in every run
while `f` comes out 242 ± 20% too high. The other is a slow learning rate: at α = 0.01 `k`
comes out 51 ± 9% too low, fitted as 0 in some runs. A low γ biases `f` about as on the app's
task (−74 ± 1% at 0.5) and `k` less (+17 ± 3%). For the ratio, `BOUND` and `SIGMA` keep
`f / k` within 8%, γ moves it (−52 ± 2% at 0.8), and α moves it by 9 to 35% wherever `k`
stays above 0. The likely reason `k` holds up on the app's task is the redo decisions,
whose cost varies more than at any other decision. All of these fits used γ = 0.9,
`ACHIEVEMENT_SCALE = 4`, the continuing bootstrap and `T_DUR = 7.0`.

---

## The recording flaw in V1 to V3 (fixed 2026-10-25)

In the app, answering "I'm done" at the start prompt closes the app. A session therefore
holds at most one stop, and the decision to come back is opening the app, which nothing
records (its "reaction time" is hours). Every simulator before V4 recorded decisions a
person in the app cannot give:

- **Until 2026-09-27** (V1, V2 and the first days of V3) every start draw was recorded, at
  the one cost the learner had. A stop used up a tick, and the next draw was another
  recorded start decision.
- **From 2026-09-27** a stop ended the session only on the third in a row
  (`SESSION_EXIT_STREAK = 3`). After that every draw was a cold start, recorded at the
  cold-start cost, until one came up GO.
- **A draw that timed out counted as not starting**, and at the redo prompt as not
  redoing. In the app nothing times out: a slow click still carries out the choice, and
  only the fit reads it as undecided.

How much of the fitted data that was, counted on 2026-10-25 with the V3 code (seed 0).
"Rows a person could give" are every GO plus the first non-GO of each run of them, all in
session:

| run | cold-start rows | row after a non-GO is non-GO again | rows a person could give |
|---|---|---|---|
| `collect_single`, f 0.8, k 0.8, 1200 decisions | 47% | 81% | 42% |
| `collect_single`, f 1.5, k 0.5 | 16% | 57% | 71% |
| `collect_single`, f 0.5, k 1.5 | 82% | 95% | 14% |
| `controller.run`, default setting, f 0.8, k 0.8, 400 decisions | 10% | 47% | 84% |

What it did to the results:

- **The cold rows carried nearly all the cost variation at the start node.** The V3
  precision table (below) put the sd of cost at 0.154 with them and 0.012 without, and the
  expected SD of `k` from 300 start decisions at 0.140 against 0.509. Every recovery from
  start decisions alone (the single, coupled, four-learner and `T0` sweeps, and the
  single-`diff` part of the misspecification sweep) measured `k` with information a person never
  gives. The coupled pipeline's design, two learners at different cold-start costs, existed
  only in those rows.
- **Engagement and reward were counted per draw**, and a cold stop counted as a decision.
  The people who rarely start contributed long runs of cold stops (82% of the rows for f
  0.5, k 1.5), so their runs had hundreds of "decisions" that were time away.

Every simulated number in this file under V1, V2 and V3 came from such a simulator.
Results that do not run it are unaffected: the uncoupled pipeline (designed data), the
drift-plane and identifiability figures, and anything from human sessions. The app always
followed the rule; its scripted regression session did not change with the fix.

---

## V3, retired 2026-10-25 (the recording flaw)

These are the results the README held under V3 on 2026-10-25, copied as they stood. Each
was re-measured under V4 the same day with the same command; the README has the new
numbers. Cross-references ("above", "see ...") point to the README as it was then; the
results files are in git history (commit `487a533`), and so is the V3 coupled recovery
plot.

### Which difficulty and whether to show feedback; lockout

**2026-10-15.** Question-type task, skips on, one setting held for each run of 300 start decisions, review 0.25, skipped questions
dropped, no controller. The target is the predicted chance of a right answer each
question is aimed at; it is a prediction from the ratings, and the chance actually
achieved was not recorded. γ = 0.9, `ACHIEVEMENT_SCALE = 4`, continuing bootstrap,
`T_DUR = 7.0`; run with `python -m experiments.task_choice`. Claims fixed before the run
(paired on seed): a peak is determined if it beats both neighbouring targets beyond 2 SE;
the feedback crossover is established if shown − hidden is positive beyond 2 SE at one
target and negative beyond 2 SE at a harder one.

Engagement, P(start next set), by target, feedback shown, 16 seeds (descriptive; no
claim was fixed in advance for it):

| person | 90% | 75% | 60% | 45% | 30% | 20% | targets within 2 SE of the best |
|---|---|---|---|---|---|---|---|
| f 0.6, k 1.2 | 0.19 | 0.47 | **0.60** | 0.53 | 0.09 | 0.04 | 60, 45 |
| f 1.0, k 1.0 | 0.42 | **0.80** | 0.79 | 0.78 | 0.39 | 0.16 | 75, 60, 45 |
| f 0.8, k 0.8 | 0.42 | 0.77 | 0.78 | **0.79** | 0.50 | 0.26 | 75, 60, 45 |
| f 0.4, k 0.4 | 0.48 | 0.67 | 0.72 | 0.73 | **0.74** | 0.51 | 60, 45, 30 |
| f 1.2, k 0.4 | 0.76 | **0.92** | 0.90 | 0.89 | 0.90 | 0.81 | 75, 60, 45, 30 |

- **Engagement is a plateau, and effort aversion sets its width.** Each person engages
  about equally well over two to four targets. Low `k` keeps the plateau wide into hard
  questions; the most effort-averse person's is narrow (60 to 45%) and collapses at 30%.
- **Easy questions lose people.** At a 90% target, P(start) falls to about 0.4 for most:
  near-certain right answers pay almost nothing, which is the model's boredom.

Total reward by target, the same runs:

| person | 90% | 75% | 60% | 45% | 30% | 20% | peak |
|---|---|---|---|---|---|---|---|
| f 0.6, k 1.2 | 15.9 | 59.6 | 95.1 | **100.4** | 14.3 | 4.2 | 45%, not determined |
| f 1.0, k 1.0 | 25.6 | 80.3 | 94.8 | **117.6** | 61.4 | 17.5 | 45%, determined |
| f 0.8, k 0.8 | 25.3 | 76.3 | 93.7 | **119.8** | 81.4 | 30.7 | 45%, determined |
| f 0.4, k 0.4 | 31.3 | 74.4 | 99.6 | 110.9 | **136.2** | 68.9 | 30%, determined |
| f 1.2, k 0.4 | 39.3 | 82.1 | 95.7 | 119.2 | **139.6** | 116.6 | 30%, not determined |

- **Reward peaks harder than engagement.** Within the engagement plateau each right answer
  is worth more at a harder target, so reward keeps rising until engagement falls. The two
  people with `k = 0.4` peak at 30%. For the most effort-averse person, reward picks 45%
  and engagement 60%. That is why the target range reaches down to 20%.

Feedback shown − hidden, `f = k = 0.8`, 96 paired seeds:

| target | 90% | 75% | 60% | 45% | 30% | 20% |
|---|---|---|---|---|---|---|
| P(start) | **+0.068 ± 0.010** | **+0.080 ± 0.010** | **+0.042 ± 0.006** | **+0.072 ± 0.014** | **+0.070 ± 0.023** | **+0.051 ± 0.021** |
| total reward | **+2.9 ± 0.9** | **+5.6 ± 1.5** | −1.1 ± 1.4 | +3.5 ± 2.6 | +8.4 ± 4.8 | **+8.1 ± 3.7** |

- **Showing feedback raises engagement at every target**, by 0.04 to 0.08, each beyond
  2 SE (2.4 to 7.9 SE). A seen right answer lands as reward at once instead of being
  discounted to the end of the set.
- **On reward it helps at easy targets and is too noisy to call at hard ones.** At 20 to
  30% a run's total depends heavily on runs of luck, so the paired difference varies about
  five times more than at 90%. The 20% result (2.2 SE) is one of six tests and should not
  carry weight alone.
- **Across people (2026-10-15).** The 16 people of the 4×4 grid, six targets, shown and
  hidden, 16 paired seeds each (`python -m experiments.feedback_grid`, which also prints
  the next two bullets). Claim fixed before the run: showing feedback never lowers
  engagement if at most 4 of the 96 person × target cells fall below zero beyond 2 SE and
  none beyond 3 SE. **It holds: 0 cells below zero beyond 2 SE**, 87 of 96 positive. The
  per-person claim that it helps beyond 2 SE at every target where the person starts at
  least 10% of the time held for 1 of 16; 16 seeds per cell are too few. Pooled over
  targets (descriptive), it raised P(start) beyond 2 SE for 13 of 16 people, by 0.015 to
  0.081; the other three have `k = 1.5` and barely start.
- **By difficulty, over all 16 people** (256 paired runs per target): P(start) shown −
  hidden was +0.031, +0.034, +0.027, +0.039, +0.050, +0.044 at 90, 75, 60, 45, 30, 20%,
  each beyond 2 SE. Total reward shown − hidden was +1.0 ± 0.5, +1.4 ± 1.0, −0.2 ± 1.2,
  +2.6 ± 1.9, **+7.7 ± 2.1**, **+8.1 ± 1.8**: with feedback shown, people earn more at
  hard targets, where the one-person run above could not tell.
- **Lockout (2026-10-15, `python -m experiments.lockout`).** Lockout is a run in which the
  person almost never starts again (start rate below 0.10 over 300 decisions, defined
  before the run). Four
  effort-averse people (f, k = 0.6/1.0, 0.6/1.2, 1.0/1.2, 1.0/1.5), targets 75, 60 and 45%,
  64 paired seeds each. Claims fixed before the run: pooled, lockout is more common with
  feedback hidden: **holds narrowly**, 11.6% against 9.1% of 768 runs, +0.025 ± 0.011
  (2.3 SE). Per person: holds for the two with `f = 1.0`, not for the other two, and
  `f = 0.6, k = 1.2` went the other way within 2 SE. A 16-run pattern that suggested
  feedback protects that person from lockout did not replicate. In runs that did not lock
  out, showing feedback raised the start rate by 0.07 to 0.08 for all four (descriptive).
- **f and k set the two ends of the engagement curve** (same runs, feedback shown). At a
  90% target P(start) is 0.03 to 0.43 for `f = 0.2` and 0.53 to 0.84 for `f = 1.5`: easy
  questions lose low-`f` people most. At 20% it is 0.51 to 0.88 for `k = 0.2` and 0.02 to
  0.07 for `k = 1.5`. The best target ranges from 30% to 75% across the 16 people; single
  peaks are noisy at 16 seeds, the two ends are not.
- **No crossover.** Hiding feedback never won beyond 2 SE on either measure. By the reward
  rule above the sign flip counts as "suggested", but it is not the predicted one. The
  earlier result that pointed to a flip at 30% is in `RETIRED.md`.

### The controllers

- **It found the redo prompts on its own.** The redo decision is where cost varies most
  (`0.15 · min(1/p, 8)`, about 4× across difficulties), and the controller chose a
  redo-prompt setting on 93% of its updates. Random probing over the same 96 settings
  picked one 11% of the time and saw about 5 redo prompts per person
  (`python -m experiments.controllers`).

**Measuring costs no detectable reward (2026-10-11).** Four ways of choosing settings were
run on the same 32 simulated people: a 4 × 4 grid of f and k in {0.2, 0.6, 1.0, 1.5}, 2
seeds each. Each run had 300 start decisions, the question-type task, and skips on, and
the controllers never saw the true f and k. Settings: γ = 0.9, `ACHIEVEMENT_SCALE = 4`,
continuing bootstrap, `T_DUR = 7.0`. Pass conditions were fixed before the run.
`python -m experiments.controllers` prints this table and the three after it. It fits
every arm at 100, 200 and 300 decisions, and its fits at 300 match the original run's to
within 0.01.

| how settings were chosen | f RMSE | k RMSE | total reward | P(start next set) | redo settings chosen |
|---|---|---|---|---|---|
| fixed default | 0.093 | 0.310 | 60.0 | 0.64 | 0% |
| for reward, 84 scheduled-review settings (the app's controller until 2026-10-11) | 0.054 | 0.294 | 147.0 | 0.76 | 0% |
| for reward, all 96 settings | 0.056 | 0.223 | 142.7 | 0.75 | 35% |
| for information, all 96 (`InfoController`) | **0.038** | **0.046** | **152.4** | 0.75 | 93% |

**Over time (2026-10-15).** The same people and seeds, fitted at 100, 200 and 300 start
decisions. The spread of
cost is the standard deviation of cost across the decisions collected so far.

| how settings were chosen | k RMSE at 100 / 200 / 300 | f RMSE at 100 / 200 / 300 | sd of cost at 300 |
|---|---|---|---|
| fixed default | 0.575 / 0.622 / 0.310 | 0.152 / 0.141 / 0.093 | 0.134 |
| random every 25 decisions, 84 settings | 0.309 / 0.247 / 0.126 | 0.103 / 0.067 / 0.071 | 0.171 |
| for reward, 84 settings | 0.471 / 0.391 / 0.294 | 0.079 / 0.066 / 0.054 | 0.112 |
| for reward, 96 settings | 0.358 / 0.346 / 0.223 | 0.079 / 0.077 / 0.056 | 0.126 |
| for information (`InfoController`) | **0.090 / 0.059 / 0.046** | **0.075 / 0.056 / 0.038** | **0.272** |

Choosing for information measures `k` better at 100 decisions than every other way does at
300, and it collects data in which cost varies about twice as much from the start. Reward
planning measures `k` worse than random settings at every checkpoint.

**What measuring costs, block by block (2026-10-15).** The same 160 runs (5 arms × 32
people), with reward and start decisions recorded at 100, 200 and 300 start decisions. No
claims were fixed before this run, so these are descriptive.

| how settings were chosen | reward 1-100 / 101-200 / 201-300 | P(start) 1-100 / 101-200 / 201-300 |
|---|---|---|
| fixed default | 34.0 / 16.8 / 9.2 | 0.70 / 0.67 / 0.56 |
| random every 25 decisions, 84 settings | 41.2 / 15.0 / 7.5 | 0.60 / 0.60 / 0.44 |
| for reward, 84 settings | 62.6 / 48.8 / 35.6 | 0.73 / 0.79 / 0.76 |
| for reward, 96 settings | 64.0 / 48.4 / 30.3 | 0.74 / 0.79 / 0.71 |
| for information (`InfoController`) | 49.0 / 48.6 / 54.9 | 0.70 / 0.76 / 0.81 |

Paired differences, information − reward planning (84 / 96 settings):

- **First 100 decisions:** reward −13.6 ± 3.4 / −15.1 ± 3.2, both beyond 2 SE. P(start)
  −0.040 ± 0.024 / −0.049 ± 0.024: the first is undetermined, the second just past 2 SE.
- **101-200:** reward −0.2 ± 4.7 / +0.2 ± 4.4; P(start) −0.032 ± 0.018 / −0.038 ± 0.014.
  Reward is undetermined; the P(start) gap against the 96-setting controller is 2.7 SE.
- **201-300:** reward +19.3 ± 6.3 / +24.6 ± 6.5, both beyond 2 SE. P(start) +0.049 ±
  0.031 / +0.102 ± 0.037: the first is undetermined, the second 2.8 SE.

So measuring does cost something, early: about 14 reward and 4 to 5 points of P(start)
in the first 100 decisions. It is repaid by the third block, where the reward
planners' engagement and reward fall off and measuring's keep rising. The totals over
300 decisions (above) hide this by netting the two.

Paired differences over the 32 people (same people and seeds); a difference counts only
beyond 2 SE:

- **P1 passes.** Squared error in k, measuring − reward planning (96 settings), was
  −0.0476 ± 0.0231. That is just past 2 SE (0.0462), so it is a narrow pass. For f it was
  −0.0017 ± 0.0013, undetermined, so f is not worse. Against the app's previous controller
  the k gain is clearer: −0.0841 ± 0.0327 (2.6 SE).
- **P2 passes.** Reward, measuring − fixed default: +92.4 ± 9.1.
- **Over the whole run, measuring cost no detectable reward.** Measuring − reward planning:
  +9.7 ± 10.2, and measuring − previous controller: +5.5 ± 10.1. Both are undetermined, and
  both point estimates favor measuring. Block by block it does cost reward early and
  repay it late (above).
- **Fixing the reward controller's rollouts changed little.** Reward, 96 − 84 settings:
  −4.3 ± 3.7. k squared error: −0.0365 ± 0.0399. Both are undetermined. Given redo
  prompts it used them on 35% of updates (28 redo decisions per person, against 338 for
  measuring).
- **Reward planning leaves k poorly identified.** At 0.22 to 0.29 RMSE, k is barely
  better than with the fixed default (0.31). k came out below 0.05 for 3 of 32 people
  under the previous controller and 1 under the 96-setting one, all with true k = 0.2.
  None did under measuring. That fits the reason the measuring controller exists: reward
  planning settles on a setting, so cost stops varying. The spread of cost in "Over time"
  bears it out: 0.11 to 0.13 under reward planning at 300 decisions, against 0.27 under
  measuring.

### Recovery

**Recovery from one person (2026-10-10, `python -m experiments.recovery_sweep`).** One
simulated person, mid cold-start cost, scheduled review, 1200 recorded decisions per fit
split across four learners after 0, 200, 500 and 1000 warm-up decisions, single-`diff`
task, 4×4 grid × 3 reps (48 fits), 95% bootstrap intervals over the fits:

| f RMSE | k RMSE |
|---|---|
| **0.035** [0.028, 0.042] | **0.034** [0.025, 0.043] |

- **The pass condition is met.** It was fixed on 2026-09-13: `f` and `k` RMSE ≤ 0.05, the
  step the controller rounds its estimates to (`snap_value`), so an estimate off by about
  one step plans like the truth or its neighbour. Both upper bounds are under 0.05.
- **The worst grid points are effort-averse people who rarely start**: `f` RMSE 0.067 at
  f 0.6, k 1.5, and `k` RMSE 0.067 at f 0.2, k 1.5. The next worst for `k` is a low-`k`
  person (0.059 at f 1.0, k 0.2).

**The recovery pipelines (2026-10-20, seeded per grid point).** The same grid;
`python -m temporal recovery --mode MODE --reps R --out results/pipelines`:

| pipeline | f: r | f: RMSE | k: r | k: RMSE |
|---|---|---|---|---|
| **single**, one continuous learner, 1200 decisions (3 reps) | 0.997 | 0.037 | 0.998 | 0.033 |
| **coupled**, two stacked learners at different cold-start costs, 700 decisions (3 reps) | 0.998 | 0.031 | 0.998 | 0.030 |
| **uncoupled**, value and cost set by design, 400 per condition (5 reps) | 0.999 | 0.026 | 0.999 | 0.023 |

Use `single` (or the four-learner design above) when modelling one real participant, and
`coupled` or `uncoupled` when the experimenter controls the design. A single learner
generates its own value and cost, correlated and confined to what it happens to
experience, so it recovers less well than a designed contrast.

**Prediction error is a large part of the variation in value (2026-10-20,
`python -m experiments.value_variation`).** On the question-type task, where the target
holds `p` away from 1 and `δ` stays alive, the carried error's standard deviation is 59%
of value's (46% to 76%). Eight fits, 700 decisions each, the four people of the
persistence test × 2 seeds, settings switched by random probes: `f` RMSE 0.045, `k` RMSE
0.058, value sd 0.31 to 0.40, `corr(value, cost)` −0.50 to −0.22 (see "How value and cost
together decide what can be measured"). On the single-`diff` task a learner masters the
fixed difficulty, so `p → 1` and `δ` shrinks.

**Skips do not help estimate `f` and `k` (2026-10-15).** Twelve simulated people (4
profiles × 3 reps) who can give up on questions, 300 start decisions each (human-sized
data), settings switched at random (`python -m temporal recovery --mode persistence --reps 3`):

| fitted from | f RMSE | k RMSE |
|---|---|---|
| decisions only | **0.045** | **0.083** |
| answer and skip times only | 0.597 | 0.432 |
| both, jointly | 0.062 | 0.133 |

Adding answer and skip times to the decisions makes both parameters worse, and on their
own they cannot place `f`. A question's value, `p(1 − p)`, hardly varies across
questions, while its cost, `1/p`, varies about 4×, so skip times mostly measure `k`, and
the redo prompts already carry that. So the controller fits `f` and `k` from decisions,
and uses time on questions only for patience.

**What each part of the fit contributes, alone and together (2026-10-15,
`python -m experiments.fit_factorial`).** The 32 people of "Planning to measure" (4×4
grid × 2 seeds), question-type task, settings chosen by `InfoController`, 300 start
decisions, with a true non-decision time of 0.3 s and true patience 10 s. Each dataset is fitted 8 ways: timed-out trials kept or dropped, `T0`
fitted or pinned at 0, answer and skip times added or not (at a fixed 10 s patience,
their best case). Claims fixed before the run: a choice matters alone if switching only
it worsens squared error beyond 2 SE; two interact if the bias of switching both differs
from the sum of switching each, beyond 2 SE.

| timeouts | T0 | times | f RMSE | k RMSE | f bias | k bias |
|---|---|---|---|---|---|---|
| **kept** | **fitted** | **no** | **0.054** | **0.047** | −1.9% | −1.2% |
| dropped | fitted | no | 0.068 | 0.127 | +5.7% | +12.8% |
| kept | pinned | no | 0.282 | 0.160 | −22.8% | −16.8% |
| kept | fitted | yes | 0.064 | 0.074 | −3.5% | −5.4% |
| dropped | pinned | no | 0.274 | 0.129 | −16.8% | −5.5% |
| dropped | fitted | yes | 0.058 | 0.082 | +2.8% | +1.9% |
| kept | pinned | yes | 0.278 | 0.161 | −22.8% | −16.3% |
| dropped | pinned | yes | 0.274 | 0.139 | −17.7% | −9.8% |

- **Pinning `T0` costs the most**: `f` error about fivefold, both parameters 17 to 23% low,
  whatever else is done. Dropping timed-out trials mainly hurts `k` (beyond 2 SE for `k`,
  not `f`). Adding times worsens `f` beyond 2 SE, slightly.
- **Every pair interacts beyond 2 SE, but by 1 to 7 percentage points of bias**, small
  next to the single effects, and mostly by cancellation: dropping timeouts pushes the
  estimates up, pinning `T0` and adding times push them down. Dropping timeouts and adding
  times together leaves almost no mean bias (+2.8%, +1.9%) while `k` error is still 0.082
  against 0.047. Report error, not only bias.
- **The pipeline holds with a real non-decision time present**: `T0` recovered at
  0.31 ± 0.03 s; 8.7% of decisions timed out.

**Patience can be recovered, and errors in `f` do not spoil it (2026-10-15).** Twelve
simulated people (4 profiles × 3 reps), 300 start decisions each, settings switched at
random. `f` and `k` were fitted from decisions; patience was then fitted from time on
questions, once with the fitted `f` and `k` and once with the true ones (`python -m
temporal recovery --mode patience --reps 3`):

| true patience | fitted with fitted `f`, `k` (3 reps) | give-ups per person |
|---|---|---|
| 2 s | 2.0, 2.2, 2.6 s | 153 to 182 |
| 5 s | 5.4, 5.7, 5.7 s | 35 to 50 |
| 10 s | 11.8, 12.0, 18.6 s | 13 to 18 |
| 20 s | 12.6, 20.5, 27.9 s | 4 to 6 |

Patience was typically off by a factor of 1.31 with fitted `f` and `k`, against 1.28 with
the true ones, so errors in `f` and `k` add little. Someone who gives up at a glance (2 s)
was never mistaken for a patient person (10 s). With no give-ups patience is not
identified, so the controller keeps the 10 s default until there is one.

### Censored trials are data

PyDDM's likelihood is not renormalized over the decided region. Fit only the trials
that reached a boundary and the optimizer inflates drift at no likelihood cost,
shrinking the predicted undecided mass. The correction is to feed the censored counts
back in as undecided trials. On the recovery design (48 fits of 1200 decisions, 4×4
grid × 3 reps, four learners across the learning curve, `T_DUR = 7.0`, continuing
bootstrap, 2026-10-10, `python -m experiments.recovery_sweep`), 6,032 of 57,600
decisions (10.5%) timed out. Kept as undecided, the mean bias was −0.2% for `f` and
−0.5% for `k` (RMSE 0.035, 0.034). Dropped, it was +12.9% and +10.6% (RMSE 0.099, 0.099).

### Non-decision time

`python -m temporal recovery --mode t0 --reps 3`, 2026-10-20, seeded. One learner per
run, 1200 decisions, 3 reps per value, true `f = k = 0.8`, current model. Each dataset is fitted twice: with `T0` pinned at 0 and
with `T0` free. Means over reps:

| true T0 | f pinned | k pinned | f free | k free | T0 recovered |
|---|---|---|---|---|---|
| 0.0 s | 0.81 | 0.79 | 0.81 | 0.79 | 0.02 |
| 0.2 s | 0.78 | 0.75 | 0.86 | 0.82 | 0.21 |
| 0.3 s | 0.69 | 0.71 | 0.79 | 0.80 | 0.34 |
| 0.5 s | 0.66 | 0.67 | 0.81 | 0.80 | 0.47 |

- **Pinning it biases both parameters down, more as the true value grows**: 3 to 6% at
  0.2 s, 11 to 14% at 0.3 s, 16 to 18% at 0.5 s.
- **Freeing it removes most of the bias.** `f` and `k` land within 0.02 of the truth at
  0.0, 0.3 and 0.5 s. At 0.2 s `f` comes out 0.86. `T0` itself lands within 0.04.
- **It costs almost nothing when there is none.** With a true 0 the free fit returns 0.02.
- **It is free where real people are fitted**: the controller's estimate and the
  interface's "fit my parameters". The recovery pipelines pin it, since their simulated
  people have none.

### The person may not share the model's constants

The fit holds the discount factor γ at 0.9, the TD learning rate α at 0.05, `SIGMA` at 0.7 and `BOUND` at 1.5. Here each
simulated person differs from the model in one of the four, and the fit isn't told.

γ and α never enter the fit directly. They set the person's learned value, and the app
computes value with the defaults. To match that, a second TD learner at the defaults runs
on the same rewards as the person, and the analyst fit uses its value; this is what real
data would get. The oracle fit uses the person's own value instead, so the difference
between the two fits is the cost of a wrong γ or α. `SIGMA` and `BOUND` change only the
person's own start, redo and give-up draws. The controller's rollouts and every fit keep
the pinned values.

The setup is the app's: question types with Elo ratings, skips on, and `InfoController`
steering from the default setting. Each run has 300 start decisions plus their redo
decisions. People (f, k) = (0.8, 0.8), (1.2, 0.4) and (0.6, 1.2), 5 seeds each, with the
same seeds at every level (2026-10-21, `python -m experiments.misspecification`). Bias of
the analyst fit is (estimate − true) / true, mean ± SE of 15 fits:

| person | bias in f | bias in k | bias in f / k | undecided |
|---|---|---|---|---|
| all defaults | −2 ± 1% | +1 ± 1% | −2 ± 1% | 6.7% |
| γ = 0.5 | −54 ± 5% | +81 ± 20% | −68 ± 6% | 3.4% |
| γ = 0.7 | −47 ± 6% | +48 ± 9% | −60 ± 6% | 5.0% |
| γ = 0.8 | −41 ± 4% | +15 ± 2% | −49 ± 3% | 7.9% |
| γ = 0.95 | +51 ± 2% | −3 ± 2% | +56 ± 4% | 6.1% |
| γ = 0.99 | +145 ± 5% | −9 ± 2% | +173 ± 10% | 6.9% |
| α = 0.01 | −34 ± 2% | −10 ± 6% | −20 ± 9% | 8.1% |
| α = 0.025 | −15 ± 1% | −7 ± 2% | −8 ± 3% | 7.7% |
| α = 0.1 | +8 ± 1% | +6 ± 2% | +2 ± 2% | 6.0% |
| α = 0.2 | +11 ± 1% | +8 ± 2% | +3 ± 2% | 6.2% |
| `SIGMA` = 0.5 | −2 ± 2% | −3 ± 1% | +0 ± 2% | 11.0% |
| `SIGMA` = 0.6 | +1 ± 1% | −1 ± 1% | +2 ± 1% | 9.3% |
| `SIGMA` = 0.85 | +3 ± 2% | +1 ± 2% | +2 ± 1% | 3.1% |
| `SIGMA` = 1.0 | +6 ± 2% | +2 ± 2% | +4 ± 3% | 1.3% |
| `BOUND` = 1.0 | +61 ± 1% | +67 ± 4% | −3 ± 2% | 0.8% |
| `BOUND` = 1.25 | +20 ± 2% | +23 ± 2% | −2 ± 1% | 3.0% |
| `BOUND` = 1.75 | −15 ± 1% | −17 ± 1% | +2 ± 1% | 11.3% |
| `BOUND` = 2.0 | −25 ± 1% | −28 ± 1% | +3 ± 1% | 15.5% |

`BOUND` and `SIGMA` are constants of the accumulator. A wrong value for either changes
`f` and `k` by about the same proportion, so the ratio `f / k` stays close to the truth.
γ and α are constants of the learner. They change the value that goes into the drift,
and the ratio does not stay close.

A bound of 1.0 instead of 1.5 makes both `f` and `k` come out about 60% too high, but
`f / k` stays within 3% of the truth at every bound from 1.0 to 2.0. The share of
undecided decisions also changes with the bound, from 0.8% at 1.0 to 15.5% at 2.0, so
that share can be used to check the pinned bound against real data. `SIGMA` has little
effect: from 0.5 to 1.0, `f`, `k` and their ratio all stay within 6%, although the share
of undecided decisions falls from 11.0% to 1.3%.

γ has the largest effect. `f / k` comes out 49% too low at γ = 0.8 and 56% too high at
0.95. The oracle fit is within 5% at every γ, so the whole error comes from computing
value with γ = 0.9. A person who discounts more steeply than 0.9 looks less sensitive to
reward and more averse to effort than they are. A person who discounts less looks much
more sensitive to reward. This puts a size on the limitation that `f` is confounded with
the discount factor (see "Known limitations"). `k` is least precise at low γ, because
such a person starts few sets (12% of start decisions at γ = 0.5) and sees few redo
prompts (24, against 314 at the defaults).

A wrong learning rate mostly changes `f`: −34% at α = 0.01 and +11% at 0.2. The ratio
moves at slow rates (−20 ± 9% at 0.01, −8 ± 3% at 0.025) and stays within 3% at fast
ones.

The same command also runs the single-`diff` task of the recovery pipelines (one learner,
1200 decisions, no redo decisions). The pattern is the same with one exception: a high γ
pushes `k` toward 0. At γ = 0.95, `k` comes out 28 ± 6% too low; at 0.99 it is fitted as 0
and `f` comes out 236 ± 21% too high. A low γ biases `f` more on this task (−75 ± 3% at
0.5) and `k` less (+17 ± 3%). For the ratio, `BOUND` and `SIGMA` keep `f / k` within 4%,
γ moves it (−52 ± 1% at 0.8), and α moves it by at most 8%. The likely reason `k` holds up
on the app's task is the redo decisions, whose cost varies more than at any other
decision. All of these fits used γ = 0.9, `ACHIEVEMENT_SCALE = 4`, the continuing bootstrap
and `T_DUR = 7.0`.

### How value and cost decide what can be measured

Correlation between value and cost, or too little variation in cost, costs **precision**
instead: more decisions for the same accuracy. Expected standard deviation from 300 start decisions,
from the Fisher information of the decisions at the true `f`, `k` (16 people × 2 seeds,
default setting for starts, a fixed redo-prompt setting for starts with redos; medians;
`python -m experiments.precision`):

| decisions in the data | SD of f | SD of k | sd of cost |
|---|---|---|---|
| start decisions, cold and warm | 0.065 | 0.140 | 0.154 |
| start decisions, warm only | 0.120 | **0.509** | 0.012 |
| starts and redos, cold and warm | 0.026 | 0.098 | 0.065 |
| starts and redos, warm only | 0.025 | **0.107** | 0.057 |

A real person gives only warm starts (opening the app is the cold decision, and its "RT"
is hours), so their start decisions alone barely measure `k`. Redo decisions, whose cost
varies with how hard the missed question is, bring it within the range of the simulated
cold-and-warm data. That is why `InfoController` leans on redo prompts (see "Planning to
measure"). The correlation of value and cost is still the number to re-check after any
change to cost or value: a lever that set cost from the person's state, as `reentry_cost`
once did, can push it toward proportional (V1 cases in `RETIRED.md`).

Carrying prediction error into value (2026-09-21) raised the correlation only slightly,
because it added more variance to value than it did shared variance with cost. On the
question-type task at the default setting, `f = k = 0.8`, 400 decisions, means over 8
seeds (2026-10-20, `python -m experiments.value_variation`):

| | corr(V(0), cost) | corr(δ, cost) | corr(value, cost) | sd of value, V(0) → with δ |
|---|---|---|---|---|
| feedback on | −0.29 | −0.11 | −0.32 | 0.221 → 0.273 |
| feedback off | −0.32 | −0.13 | −0.34 | 0.221 → 0.294 |

Both channels correlate with cost for the same reason: cost rises with review load,
review brings back questions the person already missed, and those earn less than
expected. The correlation is a property of the task, not of the carry.

### Smaller V3 measurements

- At the start node, effort cost is weak and retrospective: review load adds about 0.01
  to cost on average, with a standard deviation under 0.02 (same runs as the clip check
  below). Nearly all start-node cost variation in simulation comes from sessions
  going cold and warm, which human data never shows the fit (see Human sessions). The
  redo node's cost varies far more, which is why `InfoController` leans on it.
- The prediction error is clipped at `±DELTA_CLIP` (1.0) so `value` stays on a bounded
  grid. At the default setting it binds on 0.4 to 0.5% of start decisions with feedback
  shown and 0.7 to 0.9% with it hidden, and on no redo decisions (four people, f, k =
  0.8/0.8, 1.2/0.4, 0.6/1.2, 1.2/1.2, 2 seeds × 300 start decisions, with and without redo
  prompts; 2026-10-24).
- **Why it matters for measurement.** Under the continuing bootstrap value is larger
  (mean 0.57 against 0.22) and varies about 1.5 times as much (sd 0.27 against 0.18),
  and `f` is identified from variation in value. Re-measured under V3 on 2026-10-24: f =
  k = 0.8, default setting, 8 seeds × 400 start decisions, the same runs with
  `value.CONTINUING` switched. The V2 measurements, which put the spread at about twice
  on the single-`diff` recovery task (sd 0.222 against 0.115), and whether the switch moved the reward controller closer to the best fixed setting
  (it did not), are in `RETIRED.md`.
- **Planning is about 3× faster.** One `InfoController` plan (96 settings × 6 draws
  × 25 decisions, f 0.8, k 0.8) took 15.3 s before this change and 4.6 s after it
  (2026-10-11). Re-timed on 2026-10-24, it takes about 1.5 s.

---

## V3, superseded by later V3 measurements (also under the recording flaw)

### Recovery pipelines and non-decision time, unseeded (superseded 2026-10-20)

The `single`, `coupled`, `uncoupled` and `t0` sweeps drew their datasets from whatever
state the random generators were in, so a re-run could not reproduce them. On 2026-10-20
each dataset got its own seed (`recovery.seed_point`) and the four were re-run, and the
README now holds the seeded numbers. The model, grid and reps are the same, so the
differences are sampling. The 2026-10-15 numbers:

| pipeline | f: r | f: RMSE | k: r | k: RMSE |
|---|---|---|---|---|
| single (3 reps) | 0.995 | 0.049 | 0.996 | 0.044 |
| coupled (3 reps) | 0.998 | 0.030 | 0.997 | 0.035 |
| uncoupled (5 reps) | 0.999 | 0.026 | 0.998 | 0.027 |

| true T0 | f pinned | k pinned | f free | k free | T0 recovered |
|---|---|---|---|---|---|
| 0.0 s | 0.77 | 0.80 | 0.78 | 0.81 | 0.04 |
| 0.2 s | 0.73 | 0.75 | 0.81 | 0.81 | 0.22 |
| 0.3 s | 0.69 | 0.71 | 0.79 | 0.79 | 0.28 |
| 0.5 s | 0.64 | 0.66 | 0.78 | 0.79 | 0.48 |

That run read the table as "freeing `T0` puts `f` and `k` within 0.03 of the truth at
every value". The seeded run does not bear that out: at a true 0.2 s, `f` came out 0.86.

### How much of value is prediction error, and the carry table (superseded 2026-10-20)

These were measured by hand around 2026-09-21. No script was kept, and the people,
seeds and setting were not recorded. `python -m experiments.value_variation` replaces
them and states all three, so the README's numbers can be re-run. It does not reproduce
"about 80%": in the new run the carried error has 59% of value's standard deviation (46%
to 76%). The old figures:

- `δ` supplied about 80% of the standard deviation of value. Eight fits, 700 decisions,
  four `(f, k)` pairs × 2 seeds, random probes: `f` RMSE 0.049, `k` RMSE 0.027, value sd
  0.35 to 0.41, `corr(value, cost)` −0.22 to −0.50.
- At a held target, 400 decisions:

| | corr(V(0), cost) | corr(δ, cost) | corr(value, cost) | sd of value |
|---|---|---|---|---|
| feedback on | −0.16 | −0.14 | −0.24 | 0.178 → 0.228 |
| feedback off | −0.30 | −0.23 | −0.40 | 0.156 → 0.223 |

### Feedback shown against hidden, one person (superseded 2026-10-15)

Replaced by the README's "Which difficulty and whether to show feedback" (16 and 96
paired seeds, six targets, from a fresh person). This run planned from an unsaturated
measured state, which the new run does not, so the two are not paired. One person
(`f` 0.8, `k` 0.8), 96 paired seeds × 300 decisions, review 0.25:

| target chance right | feedback on | feedback off | paired difference |
|---|---|---|---|
| 90% | 45.8 | 44.0 | +1.75 ± 0.52 (+3.4 SE), feedback on |
| 30% | 63.4 | 64.2 | −0.79 ± 1.16 (−0.7 SE), undetermined |

At 32 seeds over 200 decisions the 30% target reached −3.90 ± 2.19 (−1.8 SE). These were
read as a suggested sign flip (hide feedback from someone missing most questions). The
2026-10-15 run found no flip: feedback shown was ahead or undetermined at every target,
and ahead beyond 2 SE at 20%.

### Single-`diff` recovery after the reaction terms were removed (superseded 2026-10-10)

One learner, 4×4 × 3 reps, 1200 decisions, continuing bootstrap, `T_DUR = 7.0`:
`f` RMSE 0.054 → 0.038, `k` 0.033 → 0.034, value sd 0.222 → 0.287, before → after the
change. Unpaired (different seeds). The "before" is V2. Replaced by the README's
recovery table (the reseeded design, four learners across the learning curve, run on
2026-10-10: `f` 0.035, `k` 0.034).

### Skips and `f`, `k` (superseded 2026-10-15)

Twelve people (4 profiles × 3 reps), 300 start decisions, settings switched at random.
The model version of this run is uncertain (after 2026-09-21, before the rerun), so it was
re-measured. The "was" column is the same test under the V2 five-parameter fit, before
patience and lapses existed, at a fixed 10 s, with one person defined by reaction terms.

| fitted from | f RMSE | k RMSE |
|---|---|---|
| decisions only | 0.049 (was 0.380) | 0.099 (was 0.160) |
| answer and skip times only | 0.517 (was 1.238) | 0.396 (was 0.475) |
| both, jointly | 0.066 (was 0.376) | 0.123 (was 0.165) |

The conclusion is unchanged under the rerun. The "was" column showed thin data is where
dropping three parameters pays: `f` RMSE on human-sized data went from 0.380 to 0.049.

### Patience recovery (superseded 2026-10-15)

Same design, model version uncertain. The rerun gives up far more often per person
(153 to 182 at 2 s, against 24 to 42 here), so these runs did not share a model.

| true patience | fitted, range over 3 reps | give-ups per person |
|---|---|---|
| 2 s | 2.5 to 2.8 s | 24 to 42 |
| 5 s | 3.8 to 5.4 s | 26 to 66 |
| 10 s | 9.1 to 16.4 s | 7 to 54 |
| 20 s | 14.9 to 24.9 s | 2 to 15, and one person with none |

Factor 1.30 with fitted `f` and `k`, 1.26 with true ones; with the person who never gave
up included, 1.50.

---

## V2 (`T_DUR = 7.0`, continuing bootstrap, reaction terms still in the drift; recording flaw)

### Single-learner recovery and its pass condition

1200 recorded decisions per fit, 4×4 grid × 3 reps, `T_DUR = 7.0`, 95% bootstrap
intervals over the 48 fits:

| pipeline | f RMSE | k RMSE | value sd |
|---|---|---|---|
| one learner, terminal bootstrap | 0.079 [0.059, 0.098] | 0.029 [0.024, 0.033] | 0.115 |
| one learner, continuing bootstrap | 0.054 [0.042, 0.064] | 0.033 [0.027, 0.037] | 0.222 |
| four learners across the learning curve, continuing | 0.049 [0.036, 0.061] | 0.041 [0.034, 0.049] | 0.230 |

- Reseeding against one continuous learner, both continuing: `f` −0.005 [−0.015, +0.006],
  `k` +0.009 [0.000, +0.018].
- Continuing against terminal bootstrap, one learner: `f` −0.026 [−0.045, −0.006].
- Errors concentrated at `f = 1.5` (per-point `f` RMSE 0.03 to 0.11).

The original pass condition, `f` RMSE near 0.035, belonged to a design where the
experimenter sets value and cost orthogonally (the uncoupled pipeline reached 0.030 that
way) and was retired on 2026-09-13. Its replacement, fixed before its test reps, was
`f` and `k` RMSE ≤ 0.05 on 3 fresh reps (one person, mid cold-start cost, scheduled
review, continuing bootstrap, `T_DUR = 7.0`, 1200 decisions split across learners after
0, 200, 500 and 1000 warm-up decisions). It passed: `f` 0.045 [0.037, 0.053], `k` 0.042
[0.030, 0.057]; worst at (f 0.2, k 1.5) 0.065 and (0.6, 1.5) 0.061. The same condition is
met under V3 (README, Current results).

### Value bootstrap: what the switch did

At `f = k = 0.8`, `T_DUR = 7.0`, 600 decisions: `V(0)` settled near 0.17 (continuing fixed
point `γ³r/(1−γ⁴)` ≈ 0.15) against 0.07 under the terminal bootstrap, and the same person
played 268 sets instead of 146. The fixed default earned more under the continuing
bootstrap: 54.6 → 74.5 for f 0.8, k 0.8, and 16.3 → 30.0 for f 0.6, k 1.2.

Whether the continuing bootstrap brings the reward controller (given true parameters)
closer to the best fixed setting. Same five people, 8 seeds, `T_DUR = 7.0`, best fixed
setting picked on held-out seeds, ratio of mean rewards:

| person | terminal | continuing | continuing − terminal |
|---|---|---|---|
| f 0.8, k 0.8 | 77.8% ± 8.9% | 95.1% ± 12.8% | +17.3% ± 15.7%, undetermined |
| f 1.2, k 0.4 | 77.3% ± 10.3% | 74.2% ± 10.2% | −3.1% ± 14.5%, undetermined |
| f 0.6, k 1.2 | 103.0% ± 32.2% | 90.8% ± 22.1% | −12.2% ± 39.3%, undetermined |
| put off by visible misses | 82.5% ± 15.9% | 83.1% ± 6.6% | +0.6% ± 17.2%, undetermined |
| spurred on by visible misses | 71.8% ± 19.7% | 81.4% ± 7.9% | +9.6% ± 21.2%, undetermined |
| mean over the five | 84.3% ± 8.7% | 85.4% ± 5.9% | +1.0% ± 10.5%, undetermined |

It did not. Under the continuing bootstrap the gap to the best fixed setting was beyond
2 SE for three people: −67.2 ± 27.4 (f 1.2, k 0.4), −40.5 ± 17.3 (put off), −44.6 ± 19.7
(spurred on). The last two people need the reaction terms and cannot be rebuilt.

### Does the reward controller help? (8 seeds, terminal bootstrap)

Five simulated people measured like a human (Elo-rated question types, controller never
sees the truth, patience 10 s, leaving from the first question after coming back), 300
start decisions, 8 seeds, `T_DUR = 7.0`, held to the terminal bootstrap. Two of the five
people are defined by `b_seen` / `b_unseen`. Total reward, mean ± SE over seeds:

| person | fixed default | random switching | controller | controller given true parameters | best fixed setting* |
|---|---|---|---|---|---|
| f 0.8, k 0.8 | 54.6 ± 2.5 | 58.8 ± 6.6 | 148.8 ± 19.3 | 140.9 ± 20.0 | 181.2 ± 13.5 |
| f 1.2, k 0.4 | 68.3 ± 5.1 | 83.9 ± 4.5 | 188.2 ± 27.8 | 194.1 ± 29.8 | 251.2 ± 5.0 |
| f 0.6, k 1.2 | 16.3 ± 4.4 | 18.0 ± 5.7 | 38.2 ± 11.8 | 39.1 ± 9.7 | 37.9 ± 11.7 |
| f 0.8, k 0.8, put off by misses they see (`b_seen` −1.0, `b_unseen` +0.8) | 8.4 ± 1.4 | 24.7 ± 9.1 | 37.5 ± 16.2 | 195.9 ± 17.4 | 237.6 ± 33.7 |
| f 0.8, k 0.8, spurred on by misses they see (`b_seen` +0.8, `b_unseen` −1.0) | 63.4 ± 4.7 | 26.1 ± 8.2 | 179.2 ± 23.3 | 170.5 ± 29.8 | 237.6 ± 33.7 |

\* The best of the 84 settings held fixed, picked on 8 other seeds and scored on these;
for every person review 0, skipped questions dropped, and a 45% or 60% target.

| person | controller − fixed default | controller − random switching | controller − given true parameters |
|---|---|---|---|
| f 0.8, k 0.8 | +94.3 ± 19.3, win | +90.1 ± 22.2, win | +7.9 ± 10.6, undetermined |
| f 1.2, k 0.4 | +119.9 ± 27.7, win | +104.2 ± 28.4, win | −5.9 ± 5.8, undetermined |
| f 0.6, k 1.2 | +21.8 ± 12.3, undetermined | +20.2 ± 12.5, undetermined | −0.9 ± 14.7, undetermined |
| put off by visible misses | +29.1 ± 14.9, undetermined | +12.7 ± 20.8, undetermined | −158.4 ± 22.8, loss |
| spurred on by visible misses | +115.8 ± 25.8, win | +153.1 ± 25.9, win | +8.7 ± 10.1, undetermined |

Also from this run: the put-off person's controller hid feedback on 14% ± 6% of decisions
with the fit and 76% ± 7% given true parameters; given true parameters it reached about
77% of the best fixed setting for two people (−40.3 ± 17.9, −57.1 ± 27.0); skip shares
ran 1.3% to 14.0% under the controller and 4.0% to 17.8% under random switching, not
compared under the rule; a quarter of runs ended on a random probe. It replaced a 2-seed
table at `T_DUR = 3.0` whose "four of five", "84 to 99% of the best fixed setting" and
"probes cost reward" claims did not survive. The reward controller is no longer what the
app runs (README, "Planning to measure").

### Non-decision time pinned at 0 (V2 drift)

One learner, 1200 decisions, 3 reps per value, `T_DUR = 7.0`, continuing bootstrap,
true `f = k = 0.8`, fitted with `T0` pinned and free:

| true T0 | f pinned | k pinned | f free | k free | T0 recovered |
|---|---|---|---|---|---|
| 0.0 s | 0.82 | 0.80 | 0.83 | 0.81 | 0.03 |
| 0.2 s | 0.74 | 0.74 | 0.80 | 0.80 | 0.23 |
| 0.3 s | 0.73 | 0.72 | 0.82 | 0.80 | 0.31 |
| 0.5 s | 0.69 | 0.68 | 0.82 | 0.80 | 0.48 |

Pinning cost 8 to 15%; freeing it removed the bias. An earlier version at `T_DUR = 3.0`,
terminal bootstrap, pinned fits only, reported −9.9% to −15.5%.

### What the longer deadline did to simulated people

At `f = k = 0.8`, terminal bootstrap: 141 sets in 400 start decisions at 7.0 s against 51
at 3.0 s. Someone bored by easy wins: 109 sets at a 90% target and 170 at 60%, against
49 and 74. With the continuing bootstrap: 243, 195 and 250; the boredom effect shrank
from 36% fewer sets at a 90% target to 22%.

### Reaction-term recovery

On a balanced design (every miss × feedback × cost combination equally often) 288
decisions recovered the signs at about a quarter of the true sizes, and 720 recovered all
five. Measured like a human (one person, Elo-rated question types, settings switched at
random every 25 decisions, four people × 3 reps, 1200 decisions): RMSE `f` 0.083, `k`
0.048, `b_seen` 0.077, `b_unseen` 0.060, `b_fb` 0.033; all 36 reaction estimates had the
right sign. Retired with the terms on 2026-09-21: they had no mechanism behind them.

---

## V1 (`T_DUR = 3.0`, terminal bootstrap; recording flaw)

### Recovery pipelines

| pipeline | f: r | f: RMSE | k: r | k: RMSE |
|---|---|---|---|---|
| single, one learner (3 reps) | 0.986 | 0.088 | 0.997 | 0.036 |
| coupled, two stacked learners (3 reps) | 0.994 | 0.055 | 0.998 | 0.029 |
| uncoupled, value as a design constant (5 reps) | 0.998 | 0.030 | 0.998 | 0.029 |

The figure of this run, `assets/initiation_recovery_coupled.png`, was redrawn under V3 on
2026-10-15; the V1 version is in git history.

### The hard-right-answers reward against fraction right

| pipeline | f RMSE before → after | k RMSE before → after |
|---|---|---|
| single | 0.058 → 0.088 | 0.059 → 0.036 |
| coupled | 0.049 → 0.055 | 0.032 → 0.029 |

Sets played in 400 decisions, `f = k = 0.8`, 4 seeds:

| reward | target 90% | 75% | 60% | 45% |
|---|---|---|---|---|
| fraction right (old) | 120 | 97 | 66 | 41 |
| hard right answers, scale 1 | 24 | 24 | 24 | 24 |
| hard right answers, scale 4 | 46 | 60 | 86 | 106 |

Unscaled, value sat about 4× below cost and every simulated person gave up whatever the
difficulty. With the old fraction-right reward, the same learner, settings and seeds
reproduced the pre-refactor result exactly (246.8 sets per learner).

### Which difficulty earns most (superseded 2026-10-15 under V3)

Total reward peaked mid-range for all five people (400 decisions, 4 seeds):

| person | peak target | total reward at 90% / 60% / 45% / 30% / 20% |
|---|---|---|
| f 0.8, k 0.8 | 45% | 22 / 62 / 88 / 69 / 46 |
| f 1.2, k 0.4 | 30% | 42 / 89 / 113 / 138 / 123 |
| f 0.6, k 1.2 | 45% | 9 / 14 / 16 / 10 / 7 |
| f 0.4, k 0.4 | 45% | 28 / 65 / 94 / 77 / 52 |
| f 1.0, k 1.0 | 45% | 21 / 53 / 77 / 62 / 34 |

The three objectives rejected against total reward were measured here too: episodes
completed and questions answered right both picked the easiest setting for everyone;
challenge attempted (`1 − p` over every question) kept rising to a 20% target for some
people. The first reason does not hold under V3: sets played and P(start) are
among the lowest at a 90% target (README, "Which difficulty and whether to show
feedback").

### Who decides whether a missed question comes back

`f = 0.8`, 800 decisions, 5 seeds, fraction-right reward:

| k | scheduled: sets / ability / P(succ) | choice: sets / ability / P(succ) |
|---|---|---|
| 0.2 | 486 / 5.29 / 0.992 | 431 / 3.40 / 0.948 |
| 0.8 | 247 / 4.66 / 0.984 | 140 / 1.66 / 0.754 |
| 1.2 | 55 / 2.55 / 0.826 | 32 / 0.68 / 0.545 |

The effort-aversion spiral under `choice`: at `k = 1.2`, 32 sets in 800 decisions against
55 under scheduled review.

### The redo node and identification (single-`diff` task, redo on every failure)

| `diff` | redo draws | f start only | f stacked | k start only | k stacked |
|---|---|---|---|---|---|
| 0.1 | 39 | 0.051 | 0.052 | 0.109 | 0.108 |
| 0.5 | 91 | 0.096 | 0.095 | 0.048 | 0.044 |

Redo cost barely varies on that task. On the question-type task under V3 the redo node
carries most of what identifies `k` (README, "Planning to measure").

### Smaller V1 measurements

- **Fitting decided trials only** returned (1.28, 1.27) at a true (0.8, 0.8), a 60%
  overestimate. Replaced by the README's V3 measurement (+12.9% / +10.6%).
- **Before the cost restructure**, one run charged one constant cost, and `k̂` sat at 0.42
  to 0.55 against a truth of 0.80 regardless of data; `collect_coupled` pooled two
  simulations at different costs to make the contrast.
- **Value-cost correlation.** `+0.90` once collapsed the `k` estimate to zero; `−0.89`
  appeared at (f 1.5, k 1.0) under scheduled review, where recovery held. The principle
  stands (README); these numbers are V1.
- **The reward controller's rollouts.** For a person put off by misses they see, hiding
  feedback earned about 40× the reward, yet 4 × 80 rollouts measured the gain at +21 ± 12
  and the controller kept feedback on; given true parameters it finished one run at 52
  against 210 for the best fixed setting. With the long re-test it hid feedback from its
  first plan: 89 reward over 200 decisions against 2.6 at the default.
- **Lockout.** At high re-entry cost a learner recorded 0 GOs in 200 decisions.
- **Elo serving.** On a person perfect at addition and ~75% at 2-digit × 1-digit
  multiplication, 60 answers at a 75% target stopped serving addition; 11 of the last 20
  questions were 2-digit × 1-digit. Measured before the first-showing rule.

### Planning time before the 2026-10-11 speedup

Over 84 settings at `T_DUR = 7.0`, about 150 decisions of history: 21 to 27 s with known
parameters, 60 to 250 s with a refit. Replaced by the README's 4.6 s.

---

## V0 (engagement score, particle filter)

The first model scored engagement from `f`, an effort cost and a boredom rate `b`, and
estimated them with a particle filter. Recovery failed: in the last recorded sweep `b`
came back near 0.94 whatever its true value. Replaced by the drift-diffusion model in May 2026.

---

## Claims withdrawn under V4 (2026-10-28)

| claim | where it stood | replaced by | why |
|---|---|---|---|
| "`SIGMA`, `BOUND` and `T_DUR` are held fixed so they cannot absorb variance; freeing them removes the identifiability" | README, "Fixed parameters carry the identifiability"; `accumulator.py`'s docstring | README, "What can be fixed, and what fixing costs": `SIGMA` must be fixed, `BOUND` can be fitted, `T_DUR` is not a parameter | Only a common rescaling of drift, bound and noise is unobservable, so one of the three sets the unit; with the noise fixed the bound is identified, which is the standard DDM's own convention. `T_DUR` is where the analysis stops reading a decision, not something a person has. The measured test is "The bound can be fitted". |
| "`f` is identified only up to γ", as a property of the model | README, "Reporting conventions" and the first known limitation | "up to γ unless γ is fitted" | γ can be recovered from the app's decisions (README, "Fitting the discount factor": the estimate was the true γ in 60 of 60 runs, and `f` unbiased once it was fitted) |
| Fisher information "has not been used as a diagnostic", under deferred next steps | README, "Next steps" | `experiments/recovery_lhc.py` computes it for `f`, `k`, γ, `BOUND` and `T0` and checks its standard errors against the fits | built |

## Implementations that did not pan out

| implementation | model | what replaced it | why |
|---|---|---|---|
| particle filter for `f`, `k`, `b` | V0 | pyddm maximum likelihood | did not recover the parameters |
| boredom rate `b`, time-since-engagement cost | V0 | boredom as sustained `|δ| ≈ 0` (V3) | no mechanism; not recoverable |
| fraction-right reward | V1 | hard right answers `4·Σ(1 − p)/n` | made the easiest setting always the most rewarding |
| `difficulty` as a TD feature | V1 | `φ = [1, stage position]` | collinear with the intercept, ~1% of `V(0)` |
| 3-second countdown on prompts | V1 interface | prompts wait; slow choices count as undecided at fit time | logged "decisions" when nobody chose |
| `T_DUR = 3.0` | V1 | 7.0 s | discarded human choices slower than 3 s |
| terminal value bootstrap | V1 | continuing bootstrap | the task is a cycle; `f` recovered worse |
| `T0` pinned at 0 for real people | V1 | fitted in [0, 0.5] s | biased `f` and `k` 8 to 15% low |
| reaction terms `b_seen`, `b_unseen`, `b_fb` (five-parameter fit) | V1, V2 | prediction error carried in value; reward lands when shown | patched a learner that produced no mid-set error; no mechanism |
| `f` RMSE ≈ 0.035 pass condition for one learner | V2 | `f`, `k` RMSE ≤ 0.05 | belonged to a designed, not self-generated, value range |
| seeding learners across the learning curve to widen value | V2 | kept as the recovery design, not as a fix | did nothing detectable for `f` |
| joint fit of decisions with answer and skip times | V2, V3 | decisions for `f` and `k`; times for patience only | made `f` and `k` worse in simulation (under V4 it changes neither detectably, and the choice stands) |
| reward-planning `Controller` as the app's controller | V2, V3 | `InfoController` (2026-10-11) | left `k` poorly measured (RMSE 0.22 to 0.29) |
| 84 settings, rollouts always scheduling review | V3 | 96 settings, rollouts follow each setting's review mode | planned a task the person never saw |
| recording every start draw: stops after stops, and every cold start | V1 to V3 simulator | one stop ends the session; time away and the return are not recorded (V4) | a person in the app cannot give those rows, and they carried most of the start node's cost variation |
| a timed-out draw counted as not starting, or not redoing | V1 to V3 simulator | the diffusion runs on past `T_DUR` to the bound it reaches; the fit still reads the draw as undecided (V4) | in the app a slow click still carries out the choice |
| counting runs and rollouts in decisions | V1 to V3 | ticks: a start decision in a session, or a chance to come back while away (V4) | with stops unrecorded, a run counted in decisions no longer charges for time away |
| `InfoController`'s 96 settings as the comparison's settings (2026-10-29: fixed default, random and reward planning against it on the 128 hypercube people) | V4 | 384 settings: redo prompts at the end of the set when feedback is hidden, and set length (README, "The app's InfoController and reward planning, on the same people") | six of the 96 offer redo prompts with feedback hidden, which never fire, so hiding feedback cost the measuring controller its redos and it showed feedback before 99% of start decisions. On that run `k` RMSE at 300 ticks was 0.259 under information planning against 0.729 to 0.868, and P(start) was 0.028 lower than under reward planning (`results/controller_full/runs_*_base.csv` at commit `16e1b65`, arms `random`, `reward`; the V5 re-run keeps only the fixed default) |
| precision table rows "cold and warm" and "warm only" | V3 | one row per kind of decision, all warm (V4) | cold starts are never recorded |
