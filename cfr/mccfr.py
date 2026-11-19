"""Monte Carlo CFR with external and outcome sampling (Lanctot et al., 2009)."""

import itertools

import numpy as np
import pyspiel

from cfr.core import TabularSolver


def sample(rng: np.random.Generator, probs: list[float]) -> int:
    """Draws an index from `probs` the same way `np.random.choice(len(probs), p=probs)` does."""
    u = rng.random()
    cdf = list(itertools.accumulate(probs))
    total = cdf[-1]
    for i, c in enumerate(cdf):
        if c / total > u:
            return i
    raise ValueError(f"cannot sample from {probs}")


class _MonteCarloSolver(TabularSolver):
    def __init__(self, game: pyspiel.Game, rng: np.random.Generator):
        super().__init__(game)
        self.rng = rng

    def iterate(self) -> None:
        self.iteration += 1
        for player in (0, 1):
            self._traverse(self.game.new_initial_state(), player)

    def _traverse(self, state: pyspiel.State, player: int) -> float:
        raise NotImplementedError


class ExternalSamplingSolver(_MonteCarloSolver):
    """Tries every action of the traverser and samples the opponent's actions and chance."""

    def _traverse(self, state: pyspiel.State, player: int) -> float:
        self.nodes_touched += 1
        if state.is_terminal():
            return state.player_return(player)
        if state.is_chance_node():
            outcomes = state.chance_outcomes()
            action = outcomes[sample(self.rng, [prob for _, prob in outcomes])][0]
            return self._traverse(state.child(action), player)

        node = self.table.node(state)
        strategy = node.strategy.tolist()
        if node.player != player:
            node.strategy_sum += node.strategy
            action = node.legal_actions[sample(self.rng, strategy)]
            return self._traverse(state.child(action), player)

        child_values = [self._traverse(state.child(action), player) for action in node.legal_actions]
        value = 0.0
        for prob, child_value in zip(strategy, child_values):
            value += prob * child_value
        node.regrets += np.array(child_values) - value
        node.update_strategy()
        return value


class OutcomeSamplingSolver(_MonteCarloSolver):
    """Samples one hand per traversal. The traverser explores uniformly with probability `epsilon`."""

    def __init__(self, game: pyspiel.Game, rng: np.random.Generator, epsilon: float = 0.6):
        super().__init__(game, rng)
        if not 0 < epsilon <= 1:
            raise ValueError("epsilon must be in (0, 1]")
        self.epsilon = epsilon

    def _traverse(self, state: pyspiel.State, player: int) -> float:
        return self._episode(state, player, 1.0, 1.0, 1.0)

    def _episode(self, state: pyspiel.State, player: int, my_reach: float, opp_reach: float,
                 sample_reach: float) -> float:
        """Sampled value of `state` for `player`. `opp_reach` includes chance, and `sample_reach`
        is the probability that the sampling got to `state`."""
        self.nodes_touched += 1
        if state.is_terminal():
            return state.player_return(player)
        if state.is_chance_node():
            outcomes = state.chance_outcomes()
            action, prob = outcomes[sample(self.rng, [prob for _, prob in outcomes])]
            state.apply_action(action)
            return self._episode(state, player, my_reach, prob * opp_reach, prob * sample_reach)

        node = self.table.node(state)
        strategy = node.strategy.tolist()
        mine = node.player == player
        if mine:
            explore = self.epsilon * (1.0 / len(strategy))
            sampling = [explore + (1.0 - self.epsilon) * prob for prob in strategy]
        else:
            sampling = strategy
        index = sample(self.rng, sampling)
        state.apply_action(node.legal_actions[index])
        if mine:
            child_value = self._episode(state, player, my_reach * strategy[index], opp_reach,
                                        sample_reach * sampling[index])
        else:
            child_value = self._episode(state, player, my_reach, opp_reach * strategy[index],
                                        sample_reach * sampling[index])

        action_value = child_value / sampling[index]
        value = strategy[index] * action_value
        if mine:
            cf_value = value * opp_reach / sample_reach
            increments = np.full(len(strategy), -cf_value)  # unsampled actions are estimated at 0
            increments[index] = action_value * opp_reach / sample_reach - cf_value
            node.regrets += increments
            node.strategy_sum += my_reach * node.strategy / sample_reach
            node.update_strategy()
        return value
