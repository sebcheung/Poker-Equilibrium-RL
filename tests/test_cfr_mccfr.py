"""MCCFR: exact agreement with OpenSpiel, unbiased updates, Kuhn convergence and the sampler."""

import collections

import numpy as np
import pyspiel
import pytest
from open_spiel.python import policy as os_policy
from open_spiel.python.algorithms import external_sampling_mccfr as os_es
from open_spiel.python.algorithms import outcome_sampling_mccfr as os_os
from scipy import stats

from cfr.core import InfoStateNode, regret_matching
from cfr.full_tree import VANILLA_CFR, CFRSolver
from cfr.mccfr import ExternalSamplingSolver, OutcomeSamplingSolver, sample
from eval.exploitability import exploitability

KUHN = pyspiel.load_game("kuhn_poker")
LEDUC = pyspiel.load_game("leduc_poker")
LEDUC_SUIT_ISO = pyspiel.load_game("leduc_poker(suit_isomorphism=True)")  # uneven deals
SOLVERS = {"es": ExternalSamplingSolver, "os": OutcomeSamplingSolver}
ORACLES = {"es": os_es.ExternalSamplingSolver, "os": os_os.OutcomeSamplingSolver}


class _GlobalRandom:
    """Draws from numpy's global RNG, like OpenSpiel's MCCFR."""

    def random(self) -> float:
        return np.random.random_sample()


class _Constant:
    def __init__(self, u: float):
        self.u = u

    def random(self) -> float:
        return self.u


@pytest.fixture
def global_rng():
    saved = np.random.get_state()
    yield
    np.random.set_state(saved)


def _info_states(game):
    return os_policy.TabularPolicy(game).states


def _reference(method, game):
    """OpenSpiel's solver, counting the states it enters."""
    ref = ORACLES[method](game)
    ref.visits = 0
    name = "_update_regrets" if method == "es" else "_episode"
    walk = getattr(ref, name)

    def counted(state, *args, **kwargs):
        ref.visits += 1
        return walk(state, *args, **kwargs)

    setattr(ref, name, counted)
    return ref


def _openspiel_policies(ref, game):
    states = _info_states(game)
    average = os_policy.tabular_policy_from_callable(game, ref.average_policy()).action_probability_array
    current = np.zeros_like(average)
    for i, state in enumerate(states):
        legal = state.legal_actions()
        info = ref._infostates.get(state.information_state_string())
        current[i, legal] = regret_matching(info[0]) if info is not None else 1.0 / len(legal)
    return states, average, current


def _check_agreement(method, game, iterations, epsilon=None):
    kwargs = {} if epsilon is None else {"epsilon": epsilon}
    ours, ref = SOLVERS[method](game, _GlobalRandom(), **kwargs), _reference(method, game)
    if epsilon is not None:
        ref._expl = epsilon  # OpenSpiel's constructor doesn't take it
    # OpenSpiel starts its tables at 1e-6 instead of 0.
    for state in _info_states(game):
        node = ours.table.node(state)
        node.regrets[:], node.strategy_sum[:] = 1e-6, 1e-6
        node.update_strategy()
    np.random.seed(5)
    for _ in range(iterations):
        ours.iterate()
    np.random.seed(5)
    for _ in range(iterations):
        ref.iteration()
    states, average, current = _openspiel_policies(ref, game)
    assert np.abs(ours.average_policy().batch_action_probabilities(states) - average).max() <= 1e-10
    assert np.abs(ours.current_policy().batch_action_probabilities(states) - current).max() <= 1e-10
    assert ours.nodes_touched == ref.visits


@pytest.mark.parametrize("method,game,iterations", [
    ("es", KUHN, 1000), ("os", KUHN, 3000),
    ("es", LEDUC, 150), ("os", LEDUC, 1500),
    ("es", LEDUC_SUIT_ISO, 150), ("os", LEDUC_SUIT_ISO, 1500),
], ids=["es-kuhn", "os-kuhn", "es-leduc", "os-leduc", "es-leduc_suit_iso", "os-leduc_suit_iso"])
def test_matches_openspiel_with_the_same_draws(global_rng, method, game, iterations):
    _check_agreement(method, game, iterations)


@pytest.mark.parametrize("epsilon", [0.1, 0.3, 0.9])
@pytest.mark.parametrize("game,iterations", [(KUHN, 1000), (LEDUC_SUIT_ISO, 500)], ids=["kuhn", "leduc_suit_iso"])
def test_os_matches_openspiel_at_other_epsilons(global_rng, game, iterations, epsilon):
    _check_agreement("os", game, iterations, epsilon)


def _profile(game) -> dict[str, np.ndarray]:
    """A fixed strategy profile that gives every action some probability."""
    rng = np.random.default_rng(7)
    profile = {}
    for state in _info_states(game):
        n = len(state.legal_actions())
        profile[state.information_state_string()] = 0.5 / n + 0.5 * rng.dirichlet(np.ones(n))
    return profile


def _freeze(solver, profile, monkeypatch):
    monkeypatch.setattr(InfoStateNode, "update_strategy", lambda node, *args: None)
    for state in _info_states(solver.game):
        solver.table.node(state).strategy = profile[state.information_state_string()].copy()


def _chance_mass(game) -> tuple[dict, dict]:
    """Per info state: the total chance probability of its histories, and how many there are."""
    mass, count = collections.Counter(), collections.Counter()

    def walk(state, chance):
        if state.is_terminal():
            return
        if state.is_chance_node():
            for action, prob in state.chance_outcomes():
                walk(state.child(action), chance * prob)
            return
        key = state.information_state_string()
        mass[key] += chance
        count[key] += 1
        for action in state.legal_actions():
            walk(state.child(action), chance)

    walk(game.new_initial_state(), 1.0)
    return mass, count


def _expected_increments(method, game, profile, monkeypatch) -> dict[str, np.ndarray]:
    """Exact expected regret and average-strategy increments per iteration, from one full-tree walk."""
    full = CFRSolver(game, VANILLA_CFR)
    _freeze(full, profile, monkeypatch)
    full.iterate()
    mass, count = _chance_mass(game)
    expected = {}
    for key, node in full.table.nodes.items():
        # ES adds the opponent's strategy once per visit, so chance weights its average updates.
        scale = 1.0 if method == "os" else mass[key] / count[key]
        expected[key] = np.concatenate([node.regrets, scale * node.strategy_sum])
    return expected


def _check_unbiased(method, game, iterations, batches, monkeypatch, every_info_state, min_hits=20):
    """With strategies frozen, the mean sampled increments must match the exact ones.

    Entries changed by fewer than `min_hits` batches are skipped. The bound is Bonferroni-corrected.
    """
    profile = _profile(game)
    expected = _expected_increments(method, game, profile, monkeypatch)
    solver = SOLVERS[method](game, np.random.default_rng(11))
    _freeze(solver, profile, monkeypatch)
    keys = list(solver.table.nodes)
    nodes = [solver.table.nodes[key] for key in keys]
    rows = []
    for _ in range(batches):
        for _ in range(iterations // batches):
            solver.iterate()
        rows.append(np.concatenate([np.concatenate([node.regrets, node.strategy_sum]) for node in nodes]))
        for node in nodes:
            node.regrets[:], node.strategy_sum[:] = 0.0, 0.0
    assert len(solver.table) == len(keys)

    rows = np.array(rows) / (iterations // batches)
    mean, se = rows.mean(0), rows.std(0, ddof=1) / np.sqrt(batches)
    hits = (rows != 0).sum(0)
    exact = np.concatenate([expected[key] for key in keys])
    tested = hits >= min_hits
    assert np.all(se[tested] > 0)
    z = np.abs(mean[tested] - exact[tested]) / se[tested]
    bound = stats.t.ppf(1 - 0.01 / (2 * tested.sum()), batches - 1)
    assert z.max() < bound, f"{z.max():.2f} standard errors (bound {bound:.2f})"
    if every_info_state:
        assert tested.all(), f"{(~tested).sum()} of {tested.size} entries have under {min_hits} hits"
    return z.max(), tested.mean()


@pytest.mark.parametrize("method", ["es", "os"])
def test_sampled_updates_are_unbiased_on_kuhn(method, monkeypatch):
    _check_unbiased(method, KUHN, 10_000, 100, monkeypatch, every_info_state=True)


@pytest.mark.parametrize("method,iterations,min_tested", [
    ("es", 3_000, 0.75), ("os", 15_000, 0.65),
], ids=["es", "os"])
def test_sampled_updates_are_unbiased_with_uneven_deals(method, iterations, min_tested, monkeypatch):
    _, tested = _check_unbiased(method, LEDUC_SUIT_ISO, iterations, 100, monkeypatch, every_info_state=False)
    assert tested >= min_tested


@pytest.mark.slow
@pytest.mark.parametrize("method,iterations", [("es", 60_000), ("os", 300_000)], ids=["es", "os"])
def test_sampled_updates_are_unbiased_with_uneven_deals_everywhere(method, iterations, monkeypatch):
    _check_unbiased(method, LEDUC_SUIT_ISO, iterations, 200, monkeypatch, every_info_state=True)


@pytest.mark.parametrize("method,epsilon,max_expl", [
    ("es", None, 0.03),
    ("os", 0.6, 0.1),
    ("os", 0.1, 0.1),
    ("os", 0.9, 0.1),
], ids=["es", "os-eps0.6", "os-eps0.1", "os-eps0.9"])
def test_reduces_kuhn_exploitability(method, epsilon, max_expl):
    for seed in range(3):
        rng = np.random.default_rng(seed)
        if epsilon is None:
            solver = ExternalSamplingSolver(KUHN, rng)
        else:
            solver = OutcomeSamplingSolver(KUHN, rng, epsilon)
        for _ in range(10_000):
            solver.iterate()
        assert exploitability(KUHN, solver.average_policy()) < max_expl


@pytest.mark.parametrize("method", ["es", "os"])
def test_same_seed_same_run(method):
    states = _info_states(LEDUC)

    def run(seed):
        solver = SOLVERS[method](LEDUC, np.random.default_rng(seed))
        for _ in range(30 if method == "es" else 300):
            solver.iterate()
        return (solver.average_policy().batch_action_probabilities(states),
                solver.current_policy().batch_action_probabilities(states), solver.nodes_touched)

    first, again, other = run(1), run(1), run(2)
    assert np.array_equal(first[0], again[0]) and np.array_equal(first[1], again[1]) and first[2] == again[2]
    assert not np.array_equal(first[0], other[0])


def test_sample_inverts_the_cdf():
    draws = (0.0, 0.1999, 0.2, 0.6999, 0.75, 0.9999)
    assert [sample(_Constant(u), [0.2, 0.5, 0.3]) for u in draws] == [0, 0, 1, 1, 2, 2]
    assert sample(_Constant(0.0), [0.0, 0.0, 1.0]) == 2
    assert sample(_Constant(0.5), [0.0, 0.5, 0.0, 0.5]) == 3
    with pytest.raises(ValueError):
        sample(_Constant(0.5), [float("nan"), 0.5])


def test_sample_draws_what_numpy_choice_draws(global_rng):
    rng = np.random.default_rng(0)
    for seed in range(2000):
        probs = rng.dirichlet(np.ones(rng.integers(1, 6)))
        if seed % 3 == 0:
            probs[rng.integers(len(probs))] = 0.0
            probs = probs / probs.sum() if probs.sum() > 0 else np.ones(len(probs)) / len(probs)
        np.random.seed(seed)
        ours = sample(_GlobalRandom(), probs.tolist())
        np.random.seed(seed)
        assert ours == np.random.choice(len(probs), p=probs)


def test_outcome_sampling_enters_only_its_path():
    solver = OutcomeSamplingSolver(LEDUC, np.random.default_rng(3))
    for player in [0, 1] * 20:
        state, before = LEDUC.new_initial_state(), solver.nodes_touched
        solver._traverse(state, player)
        assert state.is_terminal() and solver.nodes_touched - before == len(state.history()) + 1


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        OutcomeSamplingSolver(KUHN, np.random.default_rng(0), epsilon=0.0)
    with pytest.raises(ValueError):
        OutcomeSamplingSolver(KUHN, np.random.default_rng(0), epsilon=1.5)
    with pytest.raises(ValueError):
        ExternalSamplingSolver(pyspiel.load_game("kuhn_poker(players=3)"), np.random.default_rng(0))
