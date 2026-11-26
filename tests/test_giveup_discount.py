"""V5: a question's worth in the give-up accumulator is discounted to when it lands.

With feedback shown it lands at once, as before V5; with it hidden it lands with the score,
after the set's last slot, so at slot s of n it is discounted by γ^(n−1−s).
"""
import numpy as np

from temporal.controller import Environment, run
from temporal.model.params import UserParams
from temporal.model.persistence import attempts_to_frame, conditions, lands_in


def test_shown_is_undiscounted_and_hidden_waits_for_the_score():
    value, _ = conditions(0.5, 4, 0.0)
    assert value == conditions(0.5, 4, 0.0, discount=1.0)[0]
    g = 0.8
    for s in range(4):
        hidden, _ = conditions(0.5, 4, 0.0, discount=g ** (4 - 1 - s))
        assert np.isclose(hidden, value * g ** (3 - s))


def test_records_carry_the_wait_and_the_app_rebuilds_it():
    sim = run(UserParams(f=0.8, k=0.8, g=0.7), env=Environment(target_p=0.3, feedback=False),
              n_decisions=30, seed=2)
    waits = [r["lands_in"] for r in sim.state.persistence]
    assert max(waits) == 3 and min(waits) == 0
    # An app record gives its slot and whether feedback was shown instead.
    assert lands_in({"slot": 1, "stage_amt": 4, "feedback": False}) == 2
    assert lands_in({"slot": 1, "stage_amt": 4, "feedback": True}) == 0
    assert lands_in({"slot": 4, "stage_amt": 4, "feedback": False}) == 0  # after the score
    frame = attempts_to_frame(sim.state.persistence, g=0.7)
    assert len(frame) == len([r for r in sim.state.persistence if r["rt"] > 0])


def test_feedback_shown_runs_are_unchanged_by_the_discount():
    a = run(UserParams(f=0.8, k=0.8, g=0.6), env=Environment(target_p=0.3), n_decisions=30, seed=4)
    assert all(r["lands_in"] == 0 for r in a.state.persistence)
