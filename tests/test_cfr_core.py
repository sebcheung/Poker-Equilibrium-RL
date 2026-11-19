"""CFR core: regret matching, info-state tables and policy export."""

import numpy as np
import pyspiel
import pytest
from open_spiel.python import policy as os_policy

from cfr.core import InfoStateNode, InfoStateTable, TablePolicy, regret_matching
from eval.exploitability import exploitability
from eval.policy import Policy, TabularPolicyAdapter, UniformRandom, to_tabular

KUHN = pyspiel.load_game("kuhn_poker")
LEDUC = pyspiel.load_game("leduc_poker")


def test_regret_matching_normalises_positive_regret():
    assert regret_matching(np.array([2.0, -1.0, 1.0])).tolist() == pytest.approx([2 / 3, 0, 1 / 3])


@pytest.mark.parametrize("regrets", [[0.0, 0.0], [-1.0, 0.0, -3.0]])
def test_regret_matching_is_uniform_without_positive_regret(regrets):
    n = len(regrets)
    assert regret_matching(np.array(regrets)).tolist() == [1 / n] * n


def test_rm_plus_resets_negative_regret_and_rm_keeps_it():
    for plus, kept in [(False, [-1.0, 2.0]), (True, [0.0, 2.0])]:
        node = InfoStateNode(0, [0, 1])
        assert node.strategy.tolist() == [0.5, 0.5]
        node.regrets += [-1.0, 2.0]
        node.update_strategy(regret_matching_plus=plus)
        assert node.regrets.tolist() == kept and node.strategy.tolist() == [0.0, 1.0]


def test_average_strategy_normalises_weights_and_starts_uniform():
    node = InfoStateNode(1, [0, 1, 2])
    assert node.average_strategy().tolist() == [1 / 3] * 3
    node.strategy_sum += [1.0, 0.0, 3.0]
    assert node.average_strategy().tolist() == [0.25, 0.0, 0.75]


def test_table_has_one_node_per_info_state():
    table = InfoStateTable(KUHN.num_distinct_actions())
    jack_queen, jack_king = KUHN.new_initial_state().child(0).child(1), KUHN.new_initial_state().child(0).child(2)
    node = table.node(jack_queen)
    assert table.node(jack_king) is node and len(table) == 1  # player 0 holds the jack in both
    assert node.player == 0 and node.legal_actions == [0, 1]
    assert table.node(jack_queen.child(0)) is not node and len(table) == 2


def test_empty_table_policy_is_uniform():
    policy = TablePolicy({}, LEDUC.num_distinct_actions())
    assert isinstance(policy, Policy)
    assert exploitability(LEDUC, policy) == pytest.approx(exploitability(LEDUC, UniformRandom()))


def test_policy_export_plugs_into_eval():
    table = InfoStateTable(KUHN.num_distinct_actions())
    states = os_policy.TabularPolicy(KUHN).states
    for i, state in enumerate(states):
        table.node(state).strategy = np.array([0.1 * (i % 10), 1 - 0.1 * (i % 10)])
    policy = table.current_policy()
    batch = policy.batch_action_probabilities(states)
    for row, state in zip(batch, states):
        assert policy.action_probabilities(state) == {0: row[0], 1: row[1]}
    assert np.array_equal(to_tabular(KUHN, policy).action_probability_array, batch)
    assert exploitability(KUHN, TabularPolicyAdapter(policy.table)) == exploitability(KUHN, policy)


def test_policy_snapshot_is_frozen():
    table = InfoStateTable(KUHN.num_distinct_actions())
    state = KUHN.new_initial_state().child(0).child(1)
    node = table.node(state)
    current, average = table.current_policy(), table.average_policy()
    node.strategy = np.array([1.0, 0.0])
    node.strategy_sum += [0.0, 1.0]
    assert current.action_probabilities(state) == average.action_probabilities(state) == {0: 0.5, 1: 0.5}
    assert table.current_policy().action_probabilities(state) == {0: 1.0, 1: 0.0}
    assert table.average_policy().action_probabilities(state) == {0: 0.0, 1: 1.0}
