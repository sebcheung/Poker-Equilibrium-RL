"""Policy interface, baselines, tabulation and exploitability of known policies."""

import numpy as np
import pyspiel
import pytest
from open_spiel.python import policy as os_policy

from eval.exploitability import expected_values, exploitability, nash_conv
from eval.policy import AlwaysCall, Policy, TabularPolicyAdapter, UniformRandom, to_tabular

KUHN = pyspiel.load_game("kuhn_poker")
LEDUC = pyspiel.load_game("leduc_poker")


def test_baselines_satisfy_protocol():
    assert isinstance(UniformRandom(), Policy)
    assert isinstance(AlwaysCall(KUHN), Policy)


@pytest.mark.parametrize("game", [KUHN, LEDUC])
def test_always_call_never_folds_or_raises(game):
    tab = to_tabular(game, AlwaysCall(game))
    assert np.all(tab.action_probability_array.max(axis=1) == 1.0)
    for state in tab.states:
        (a, _), = AlwaysCall(game).action_probabilities(state).items()
        assert a in state.legal_actions()
        if game is LEDUC:
            assert a == 1
        else:
            assert state.action_to_string(a) == ("Bet" if 1 in state.history()[2:] else "Pass")


def test_always_call_mirror_is_zero():
    # Both players always check/call -> showdown of antes, symmetric over deals.
    for game in (KUHN, LEDUC):
        v0, v1 = expected_values(game, AlwaysCall(game), AlwaysCall(game))
        assert v0 == pytest.approx(0, abs=1e-12) and v1 == pytest.approx(0, abs=1e-12)


def test_always_call_is_exploitable():
    e = exploitability(KUHN, AlwaysCall(KUHN))
    assert e > 0.1
    assert nash_conv(KUHN, AlwaysCall(KUHN)) == pytest.approx(2 * e)


def test_tabular_adapter_matches_source():
    tab = os_policy.TabularPolicy(KUHN)
    uniform = os_policy.UniformRandomPolicy(KUHN)
    table = {k: uniform.action_probabilities(s) for k, s in zip(tab.state_lookup, tab.states)}
    assert exploitability(KUHN, TabularPolicyAdapter(table)) == pytest.approx(11 / 24)
    as_lists = {k: [v.get(0, 0.0), v.get(1, 0.0)] for k, v in table.items()}
    assert exploitability(KUHN, TabularPolicyAdapter(as_lists)) == pytest.approx(11 / 24)


def test_to_tabular_rejects_policy_with_no_legal_mass():
    class Bad:
        def action_probabilities(self, state):
            return {0: 1.0}  # Leduc fold, illegal when no bet is pending
    with pytest.raises(ValueError):
        to_tabular(LEDUC, Bad())


def test_batch_fast_path_matches_slow_path():
    class Batched(UniformRandom):
        def batch_action_probabilities(self, states):
            return np.ones((len(states), LEDUC.num_distinct_actions()))
    assert exploitability(LEDUC, Batched()) == pytest.approx(exploitability(LEDUC, UniformRandom()))
