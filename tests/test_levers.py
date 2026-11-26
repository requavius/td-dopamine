"""The controller's levers: what a held lever leaves the controller to choose from."""
from temporal.app.session import LEVERS, Session
from temporal.controller import APP_CANDIDATES


class Var:
    def __init__(self, v):
        self.v = v

    def get(self):
        return self.v


def allowed(held=()):
    me = type("S", (), {f"v_{name}": Var(name not in held) for name in LEVERS})()
    return Session.allowed_candidates(me, APP_CANDIDATES[0])


def test_every_lever_on_allows_everything():
    assert allowed() == APP_CANDIDATES


def test_a_held_lever_keeps_its_value_and_frees_the_rest():
    env = APP_CANDIDATES[0]
    for name, (_, _, key) in LEVERS.items():
        out = allowed({name})
        assert env in out and len(out) < len(APP_CANDIDATES)
        assert all(key(e) == key(env) for e in out), name


def test_all_held_leaves_only_the_current_setting():
    assert allowed(set(LEVERS)) == (APP_CANDIDATES[0],)
