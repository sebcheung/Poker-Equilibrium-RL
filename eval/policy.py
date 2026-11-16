"""Policy interface used across the project, plus baseline policies.

Any object with `action_probabilities(state) -> {action: prob}` is a policy.
Optionally it may define `batch_action_probabilities(states) -> np.ndarray`
of shape [len(states), num_distinct_actions] to make tabulation fast.
"""

from typing import Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
import pyspiel
from open_spiel.python import policy as os_policy


@runtime_checkable
class Policy(Protocol):
    def action_probabilities(self, state: pyspiel.State) -> dict[int, float]: ...


class UniformRandom:
    def action_probabilities(self, state):
        legal = state.legal_actions()
        return {a: 1.0 / len(legal) for a in legal}


class AlwaysCall:
    """Checks when no bet is pending, calls when facing one; never folds or raises."""

    def __init__(self, game: pyspiel.Game):
        self._name = game.get_type().short_name
        if self._name not in ("kuhn_poker", "leduc_poker"):
            raise ValueError(f"AlwaysCall not defined for {self._name}")

    def action_probabilities(self, state):
        if self._name == "leduc_poker":
            return {1: 1.0}  # 0 fold, 1 call/check, 2 raise
        # Kuhn: 0 pass, 1 bet. Facing a bet iff any prior betting action was a bet.
        facing_bet = 1 in state.history()[2:]  # history()[:2] are the two chance deals
        return {1 if facing_bet else 0: 1.0}


class TabularPolicyAdapter:
    """Wraps a `{info_state_string: {action: prob} | sequence}` table (e.g. CFR output)."""

    def __init__(self, table: Mapping[str, Mapping[int, float] | Sequence[float]]):
        self._table = table

    def action_probabilities(self, state):
        probs = self._table[state.information_state_string()]
        if isinstance(probs, Mapping):
            return dict(probs)
        legal = state.legal_actions()
        return {a: float(probs[a]) for a in legal}


def to_tabular(game: pyspiel.Game, policy: Policy) -> os_policy.TabularPolicy:
    """Evaluates `policy` at every info state and returns an OpenSpiel TabularPolicy.

    Probabilities are masked to legal actions and renormalised.
    """
    tab = os_policy.TabularPolicy(game)
    if hasattr(policy, "batch_action_probabilities"):
        probs = np.asarray(policy.batch_action_probabilities(tab.states), dtype=np.float64)
    else:
        probs = np.zeros_like(tab.action_probability_array)
        for i, state in enumerate(tab.states):
            for a, p in policy.action_probabilities(state).items():
                probs[i, a] = p
    probs = probs * tab.legal_actions_mask
    totals = probs.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("policy puts no mass on legal actions at some info state")
    tab.action_probability_array[:] = probs / totals
    return tab


def num_info_states(game: pyspiel.Game) -> int:
    return len(os_policy.TabularPolicy(game).state_lookup)
