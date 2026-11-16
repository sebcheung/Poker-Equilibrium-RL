"""Head-to-head matches: average chips per hand with confidence intervals.

Seats alternate every hand so positional advantage cancels out. CIs use the
t-distribution over per-hand payoffs (one seed) or over per-seed means (many seeds).
"""

from typing import Mapping

import numpy as np
import pandas as pd
import pyspiel
from scipy import stats

from eval.policy import Policy, to_tabular


def _sample(probs: Mapping[int, float], rng: np.random.Generator) -> int:
    actions = list(probs)
    p = np.fromiter(probs.values(), dtype=np.float64)
    return actions[rng.choice(len(actions), p=p / p.sum())]


def play_hand(game: pyspiel.Game, seat_policies: list[Policy], rng: np.random.Generator) -> list[float]:
    state = game.new_initial_state()
    while not state.is_terminal():
        if state.is_chance_node():
            state.apply_action(_sample(dict(state.chance_outcomes()), rng))
        else:
            state.apply_action(_sample(seat_policies[state.current_player()].action_probabilities(state), rng))
    return state.returns()


def mean_ci(x, confidence: float = 0.95) -> tuple[float, float]:
    """Mean and half-width of a t-based confidence interval."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return float(x.mean()), float("nan")
    half = stats.t.ppf(0.5 + confidence / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(half)


def play_match(game, policy_a: Policy, policy_b: Policy, num_hands: int, seed: int) -> np.ndarray:
    """Returns A's chip result for each hand; A sits in seat 0 on even hands, seat 1 on odd."""
    rng = np.random.default_rng(seed)
    out = np.empty(num_hands)
    for h in range(num_hands):
        a_seat = h % 2
        seats = [policy_a, policy_b] if a_seat == 0 else [policy_b, policy_a]
        out[h] = play_hand(game, seats, rng)[a_seat]
    return out


def head_to_head(game, policy_a, policy_b, num_hands: int, seeds) -> dict:
    """Per-seed means, then CI across seeds (plus pooled per-hand CI for reference)."""
    policy_a, policy_b = to_tabular(game, policy_a), to_tabular(game, policy_b)
    per_seed = [play_match(game, policy_a, policy_b, num_hands, s) for s in seeds]
    seed_means = [r.mean() for r in per_seed]
    mean, ci_seeds = mean_ci(seed_means)
    _, ci_hands = mean_ci(np.concatenate(per_seed))
    return {"mean": mean, "ci95_over_seeds": ci_seeds, "ci95_over_hands": ci_hands,
            "num_seeds": len(seeds), "hands_per_seed": num_hands}


def head_to_head_table(game, policies: Mapping[str, Policy], num_hands: int, seeds) -> pd.DataFrame:
    """Round robin; row agent's average chips per hand against the column agent."""
    rows = []
    names = list(policies)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = head_to_head(game, policies[a], policies[b], num_hands, seeds)
            rows.append({"agent": a, "opponent": b, **r})
    return pd.DataFrame(rows)
