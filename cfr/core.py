"""Shared pieces of the CFR solvers: info-state tables, regret matching and policy export."""

from typing import Callable

import numpy as np
import pyspiel


def _uniform(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def regret_matching(regrets: np.ndarray) -> np.ndarray:
    """Probabilities proportional to positive regret, uniform if none is positive."""
    positive = np.maximum(regrets, 0.0)
    total = positive.sum()
    if total > 0:
        return positive / total
    return _uniform(len(regrets))


class InfoStateNode:
    """Cumulative regrets, average-strategy weights and the current strategy of one info state."""

    __slots__ = ("player", "legal_actions", "regrets", "strategy_sum", "strategy")

    def __init__(self, player: int, legal_actions: list[int]):
        self.player, self.legal_actions = player, legal_actions
        self.regrets = np.zeros(len(legal_actions))
        self.strategy_sum = np.zeros(len(legal_actions))
        self.strategy = regret_matching(self.regrets)

    def update_strategy(self, regret_matching_plus: bool = False) -> None:
        if regret_matching_plus:
            np.maximum(self.regrets, 0.0, out=self.regrets)
        self.strategy = regret_matching(self.regrets)

    def average_strategy(self) -> np.ndarray:
        total = self.strategy_sum.sum()
        if total > 0:
            return self.strategy_sum / total
        return _uniform(len(self.legal_actions))


class TablePolicy:
    """A fixed `{info_state_string: action probabilities}` policy. Unseen info states play uniformly."""

    def __init__(self, table: dict[str, np.ndarray], num_actions: int):
        self.table, self.num_actions = table, num_actions

    def _probs(self, state: pyspiel.State) -> np.ndarray:
        probs = self.table.get(state.information_state_string())
        if probs is None:
            legal = state.legal_actions()
            probs = np.zeros(self.num_actions)
            probs[legal] = 1.0 / len(legal)
        return probs

    def action_probabilities(self, state: pyspiel.State) -> dict[int, float]:
        probs = self._probs(state)
        return {a: float(probs[a]) for a in state.legal_actions()}

    def batch_action_probabilities(self, states) -> np.ndarray:
        out = np.zeros((len(states), self.num_actions))
        for i, state in enumerate(states):
            out[i] = self._probs(state)
        return out


class InfoStateTable:
    def __init__(self, num_actions: int):
        self.num_actions = num_actions
        self.nodes: dict[str, InfoStateNode] = {}

    def __len__(self) -> int:
        return len(self.nodes)

    def node(self, state: pyspiel.State) -> InfoStateNode:
        """The node of the player to move at `state`, created on first visit."""
        key = state.information_state_string()
        node = self.nodes.get(key)
        if node is None:
            node = self.nodes[key] = InfoStateNode(state.current_player(), state.legal_actions())
        return node

    def average_policy(self) -> TablePolicy:
        return self._snapshot(InfoStateNode.average_strategy)

    def current_policy(self) -> TablePolicy:
        return self._snapshot(lambda node: node.strategy)

    def _snapshot(self, strategy: Callable[[InfoStateNode], np.ndarray]) -> TablePolicy:
        table = {}
        for key, node in self.nodes.items():
            probs = np.zeros(self.num_actions)
            probs[node.legal_actions] = strategy(node)
            table[key] = probs
        return TablePolicy(table, self.num_actions)


class TabularSolver:
    """Base class of the solvers. `nodes_touched` counts every game state the traversals enter."""

    def __init__(self, game: pyspiel.Game):
        game_type = game.get_type()
        if (game.num_players() != 2 or game_type.utility != pyspiel.GameType.Utility.ZERO_SUM
                or game_type.dynamics != pyspiel.GameType.Dynamics.SEQUENTIAL):
            raise ValueError(f"{type(self).__name__} needs a sequential two-player zero-sum game")
        self.game = game
        self.table = InfoStateTable(game.num_distinct_actions())
        self.iteration = 0
        self.nodes_touched = 0

    def iterate(self) -> None:
        raise NotImplementedError

    def average_policy(self) -> TablePolicy:
        return self.table.average_policy()

    def current_policy(self) -> TablePolicy:
        return self.table.current_policy()
