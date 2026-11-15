"""Head-to-head match runner."""

import numpy as np
import pyspiel
import pytest

from eval.exploitability import expected_values
from eval.match import head_to_head, head_to_head_table, mean_ci, play_match
from eval.policy import AlwaysCall, UniformRandom

KUHN = pyspiel.load_game("kuhn_poker")


def test_match_estimate_agrees_with_exact_value():
    a, b = UniformRandom(), AlwaysCall(KUHN)
    exact = 0.5 * (expected_values(KUHN, a, b)[0] + expected_values(KUHN, b, a)[1])
    res = play_match(KUHN, a, b, num_hands=40_000, seed=0)
    mean, half = mean_ci(res)
    assert abs(mean - exact) < 2 * half
    assert res.mean() == play_match(KUHN, a, b, 40_000, seed=0).mean()  # seeded


def test_self_play_is_zero_within_ci():
    r = head_to_head(KUHN, UniformRandom(), UniformRandom(), num_hands=4000, seeds=range(5))
    assert abs(r["mean"]) < 3 * r["ci95_over_seeds"]
    assert r["num_seeds"] == 5 and r["hands_per_seed"] == 4000


def test_table_has_one_row_per_pair():
    df = head_to_head_table(KUHN, {"u": UniformRandom(), "c": AlwaysCall(KUHN), "u2": UniformRandom()},
                            num_hands=200, seeds=range(2))
    assert list(zip(df.agent, df.opponent)) == [("u", "c"), ("u", "u2"), ("c", "u2")]


def test_mean_ci():
    m, h = mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and h == pytest.approx(4.303 / np.sqrt(3), rel=1e-3)
