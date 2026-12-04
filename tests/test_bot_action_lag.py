"""Retard d'action des adaptateurs Necto / Nexto : celui de leur bot.py (Necto 7 ticks, Nexto 6), hors kickoff."""
import numpy as np
import pytest
from test_necto_adapter import PADS, _random_state

from rlagent.opponents.necto import NectoOpponent
from rlagent.opponents.nexto import NextoOpponent


def _fake(cls):
    class Fake(cls):
        _load_model = staticmethod(lambda: None)

        def __init__(self):
            super().__init__(hardcoded_kickoffs=False, seed=0)
            self.calls = 0

        def build_obs(self, agent, state):
            return None, None, None

        def policy(self, q, kv, mask, beta=None):
            self.calls += 1
            return np.full(8, float(self.calls))             # action distincte à chaque décision
    return Fake()


@pytest.mark.parametrize("cls,lag", [(NectoOpponent, 7), (NextoOpponent, 6)])
def test_rows_hold_previous_action(cls, lag):
    bot = _fake(cls)
    bot.new_game(PADS)
    s = _random_state(1)
    agent = next(iter(s.cars))
    r1 = bot.act([agent], s)[agent]
    assert r1.shape == (8, 8)
    assert (r1[:lag] == 0).all() and (r1[lag:] == 1).all()             # rien d'appliqué avant la 1re décision
    r2 = bot.act([agent], s)[agent]
    assert (r2[:lag] == 1).all() and (r2[lag:] == 2).all()
    np.testing.assert_array_equal(bot.prev[agent], np.full(8, 2.0))     # obs du bot : sa dernière action
    bot.new_game(PADS)                                                  # nouvelle partie : plus rien d'appliqué
    r3 = bot.act([agent], s)[agent]
    assert (r3[:lag] == 0).all() and (r3[lag:] == 3).all()


def test_kickoff_rows_not_delayed():
    bot = _fake(NextoOpponent)
    bot.hardcoded_kickoffs = True
    bot.new_game(PADS)
    s = _random_state(1)
    agent = next(iter(s.cars))
    bot.applied[agent] = np.full(8, 9.0)
    kick = np.arange(64, dtype=np.float32).reshape(8, 8)
    bot._kickoff_rows = lambda a, st: kick
    rows = bot.act([agent], s)[agent]
    np.testing.assert_array_equal(rows, kick)
    np.testing.assert_array_equal(bot.applied[agent], kick[-1])
    assert bot.calls == 0
