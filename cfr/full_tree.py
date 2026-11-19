"""Full-tree CFR. Three switches cover vanilla CFR, CFR+ and the variants in between."""

from dataclasses import dataclass

import numpy as np
import pyspiel

from cfr.core import TabularSolver


@dataclass(frozen=True)
class CFRConfig:
    regret_matching_plus: bool = False
    alternating_updates: bool = False
    linear_averaging: bool = False


VANILLA_CFR = CFRConfig()               # Zinkevich et al. (2007)
CFR_PLUS = CFRConfig(True, True, True)  # Tammelin (2014), as in OpenSpiel's CFRPlusSolver


class CFRSolver(TabularSolver):
    def __init__(self, game: pyspiel.Game, config: CFRConfig = VANILLA_CFR):
        super().__init__(game)
        self.config = config
        self._root = game.new_initial_state()

    def iterate(self) -> None:
        self.iteration += 1
        for updating in (0, 1) if self.config.alternating_updates else (None,):
            self._walk(self._root, [1.0, 1.0], 1.0, updating)
            for node in self.table.nodes.values():
                if updating is None or node.player == updating:
                    node.update_strategy(self.config.regret_matching_plus)

    def _walk(self, state: pyspiel.State, reach: list[float], chance: float, updating: int | None) -> float:
        """Player 0's expected value at `state`. Updates the info states of player `updating`,
        or of both players if None."""
        self.nodes_touched += 1
        if state.is_terminal():
            return state.returns()[0]
        if state.is_chance_node():
            value = 0.0
            for action, prob in state.chance_outcomes():
                value += prob * self._walk(state.child(action), reach, chance * prob, updating)
            return value

        player = state.current_player()
        node = self.table.node(state)
        value, child_values = 0.0, []
        for action, prob in zip(node.legal_actions, node.strategy.tolist()):
            child_reach = reach.copy()
            child_reach[player] *= prob
            # Nothing below a state that neither player reaches gets updated, so skip it.
            if child_reach[0] == 0 and child_reach[1] == 0:
                child_values.append(0.0)
            else:
                child_values.append(self._walk(state.child(action), child_reach, chance, updating))
            value += prob * child_values[-1]

        if updating is None or updating == player:
            gains = np.array(child_values) - value
            if player == 1:
                gains = -gains
            node.regrets += (reach[1 - player] * chance) * gains
            weight = reach[player] * self.iteration if self.config.linear_averaging else reach[player]
            node.strategy_sum += weight * node.strategy
        return value
