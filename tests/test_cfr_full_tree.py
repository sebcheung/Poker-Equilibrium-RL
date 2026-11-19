"""Full-tree CFR: exact agreement with OpenSpiel's `_CFRSolver`, Kuhn equilibrium and node counts."""

import collections
import dataclasses
import itertools

import numpy as np
import pyspiel
import pytest
from open_spiel.python import policy as os_policy
from open_spiel.python.algorithms import cfr as os_cfr

from cfr.full_tree import CFR_PLUS, VANILLA_CFR, CFRConfig, CFRSolver
from eval.exploitability import expected_values, exploitability

KUHN = pyspiel.load_game("kuhn_poker")
LEDUC = pyspiel.load_game("leduc_poker")
# Uneven deals, so a regret update that ignores chance doesn't pass by luck.
LEDUC_SUIT_ISO = pyspiel.load_game("leduc_poker(suit_isomorphism=True)")
CONFIGS = [CFRConfig(*switches) for switches in itertools.product([False, True], repeat=3)]


def _name(config: CFRConfig) -> str:
    return "-".join([
        "rm_plus" if config.regret_matching_plus else "rm",
        "alternating" if config.alternating_updates else "simultaneous",
        "linear" if config.linear_averaging else "uniform",
    ])


def _reference(game, config):
    """OpenSpiel's solver, counting the states it enters that some player reaches."""
    ref = os_cfr._CFRSolver(game, **dataclasses.asdict(config))
    ref.visits = 0
    walk = ref._compute_counterfactual_regret_for_player

    def counted(state, policies, reach_probabilities, player):
        ref.visits += int(np.any(reach_probabilities[:-1] != 0))  # the last entry is chance
        return walk(state, policies, reach_probabilities, player)

    ref._compute_counterfactual_regret_for_player = counted
    return ref


def _max_diff(ours, theirs: os_policy.TabularPolicy) -> float:
    return float(np.abs(ours.batch_action_probabilities(theirs.states) - theirs.action_probability_array).max())


def _check_agreement(game, config, iterations, check_current_exploitability):
    ours, ref = CFRSolver(game, config), _reference(game, config)
    for _ in range(iterations):
        ours.iterate()
        ref.evaluate_and_update_policy()
    assert _max_diff(ours.average_policy(), ref.average_policy()) <= 1e-10
    assert _max_diff(ours.current_policy(), ref.current_policy()) <= 1e-10
    assert ours.nodes_touched == ref.visits
    assert exploitability(game, ours.average_policy()) == pytest.approx(
        exploitability(game, ref.average_policy()), abs=1e-10)
    if check_current_exploitability:
        assert exploitability(game, ours.current_policy()) == pytest.approx(
            exploitability(game, ref.current_policy()), abs=1e-10)


@pytest.mark.parametrize("config", CONFIGS, ids=_name)
def test_matches_openspiel_on_kuhn(config):
    _check_agreement(KUHN, config, 200, check_current_exploitability=True)


@pytest.mark.parametrize("config", CONFIGS, ids=_name)
def test_matches_openspiel_on_leduc(config):
    _check_agreement(LEDUC, config, 5, check_current_exploitability=False)


@pytest.mark.parametrize("config", CONFIGS, ids=_name)
def test_matches_openspiel_with_uneven_deals(config):
    _check_agreement(LEDUC_SUIT_ISO, config, 20, check_current_exploitability=True)


@pytest.mark.slow
@pytest.mark.parametrize("config", CONFIGS, ids=_name)
def test_matches_openspiel_on_leduc_long(config):
    _check_agreement(LEDUC, config, 100, check_current_exploitability=True)


def test_presets():
    assert VANILLA_CFR == CFRConfig(regret_matching_plus=False, alternating_updates=False, linear_averaging=False)
    ours, ref = CFRSolver(KUHN, CFR_PLUS), os_cfr.CFRPlusSolver(KUHN)
    for _ in range(50):
        ours.iterate()
        ref.evaluate_and_update_policy()
    assert _max_diff(ours.average_policy(), ref.average_policy()) <= 1e-10


@pytest.mark.parametrize("config,iterations,max_expl,value_tol", [
    (VANILLA_CFR, 2000, 7e-3, 1e-3),
    (CFR_PLUS, 1000, 1.5e-4, 1e-5),
], ids=["vanilla", "cfr_plus"])
def test_reaches_kuhn_equilibrium(config, iterations, max_expl, value_tol):
    solver = CFRSolver(KUHN, config)
    for _ in range(iterations):
        solver.iterate()
    avg = solver.average_policy()
    assert exploitability(KUHN, avg) < max_expl
    v0, v1 = expected_values(KUHN, avg, avg)
    assert v0 == pytest.approx(-1 / 18, abs=value_tol) and v1 == pytest.approx(1 / 18, abs=value_tol)


@pytest.mark.parametrize("game,count", [(KUHN, 12), (LEDUC, 936)])
def test_tables_cover_every_info_state(game, count):
    solver = CFRSolver(game, CFR_PLUS)
    solver.iterate()
    assert len(solver.table) == count
    assert set(solver.table.nodes) == set(os_policy.TabularPolicy(game).state_lookup)


def _count_states(state, counts):
    kind = "terminal" if state.is_terminal() else "chance" if state.is_chance_node() else "decision"
    counts[kind] += 1
    if kind != "terminal":
        for action in state.legal_actions():
            _count_states(state.child(action), counts)
    return counts


@pytest.mark.parametrize("game,chance,decision,terminal", [(KUHN, 4, 24, 30), (LEDUC, 157, 3780, 5520)])
def test_first_iteration_touches_every_state(game, chance, decision, terminal):
    counts = _count_states(game.new_initial_state(), collections.Counter())
    assert counts == {"chance": chance, "decision": decision, "terminal": terminal}
    full_walk = chance + decision + terminal
    for config, walks in [(VANILLA_CFR, 1), (CFR_PLUS, 2)]:
        solver = CFRSolver(game, config)
        solver.iterate()
        assert solver.nodes_touched == walks * full_walk


def test_rejects_games_it_does_not_solve():
    with pytest.raises(ValueError):
        CFRSolver(pyspiel.load_game("kuhn_poker(players=3)"))
