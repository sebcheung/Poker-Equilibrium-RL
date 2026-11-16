"""Game-level facts the rest of the project relies on."""

import pyspiel
import pytest
from open_spiel.python.algorithms import cfr as os_cfr

from eval.exploitability import expected_values, exploitability
from eval.policy import UniformRandom, num_info_states


@pytest.mark.parametrize("name,count", [("kuhn_poker", 12), ("leduc_poker", 936)])
def test_info_set_counts(name, count):
    assert num_info_states(pyspiel.load_game(name)) == count


@pytest.mark.parametrize("name,dim,actions", [("kuhn_poker", 11, 2), ("leduc_poker", 30, 3)])
def test_shapes(name, dim, actions):
    game = pyspiel.load_game(name)
    assert game.information_state_tensor_shape() == [dim]
    assert game.num_distinct_actions() == actions


def test_uniform_is_highly_exploitable():
    assert exploitability(pyspiel.load_game("kuhn_poker"), UniformRandom()) == pytest.approx(11 / 24)
    assert exploitability(pyspiel.load_game("leduc_poker"), UniformRandom()) > 2.0


def test_reference_cfr_reaches_kuhn_equilibrium():
    """OpenSpiel's CFR (reference only) drives exploitability to ~0 and P1's value to -1/18."""
    game = pyspiel.load_game("kuhn_poker")
    solver = os_cfr.CFRSolver(game)
    for _ in range(2000):
        solver.evaluate_and_update_policy()
    avg = solver.average_policy()
    assert exploitability(game, avg) < 2e-3
    v0, v1 = expected_values(game, avg, avg)
    assert v0 == pytest.approx(-1 / 18, abs=2e-3)
    assert v1 == pytest.approx(1 / 18, abs=2e-3)
