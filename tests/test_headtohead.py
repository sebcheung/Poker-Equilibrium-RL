import numpy as np
import pyspiel
import pytest
import torch

from eval.policy import AlwaysCall, UniformRandom
from nfsp_deepcfr.experiments.run_headtohead import (build_table, cfr_reference, load_deep_cfr, load_nfsp,
                                                     seat_averaged_value, to_markdown)
from nfsp_deepcfr.deep_cfr.train import train as train_dcfr
from nfsp_deepcfr.nfsp.train import train as train_nfsp

KUHN = pyspiel.load_game("kuhn_poker")


def test_equilibrium_is_not_beaten_and_beats_baselines():
    cfr = cfr_reference(KUHN, 2000)
    # Seat-averaged value of an equilibrium vs itself is 0; against fixed baselines it wins.
    assert seat_averaged_value(KUHN, cfr, cfr) == pytest.approx(0, abs=1e-9)
    assert seat_averaged_value(KUHN, cfr, UniformRandom()) > 0.05
    assert seat_averaged_value(KUHN, cfr, AlwaysCall(KUHN)) > 0.0


def test_table_sampled_matches_exact():
    agents = {s: {"r": UniformRandom(), "c": AlwaysCall(KUHN)} for s in range(4)}
    df = build_table(KUHN, agents, hands=20_000)
    row = df.iloc[0]
    assert abs(row.chips_per_hand - row.exact) < 3 * row.ci95 + 0.01
    assert "| r | c |" in to_markdown(df)


def test_saved_networks_round_trip(tmp_path):
    nfsp_cfg = {"game": "kuhn_poker", "episodes": 300, "num_evals": 1,
                "agent": {"hidden": [8], "replay_capacity": 1000, "reservoir_capacity": 1000}}
    train_nfsp("kuhn_poker", nfsp_cfg, 0, str(tmp_path))
    dcfr_cfg = {"game": "kuhn_poker", "iterations": 1, "num_evals": 1,
                "solver": {"strategy_hidden": [8], "traversals": 5, "advantage_train_steps": 2,
                           "strategy_train_steps": 2}}
    train_dcfr("kuhn_poker", dcfr_cfg, 0, str(tmp_path))
    state = KUHN.new_initial_state()
    state.apply_action(0)
    state.apply_action(1)
    for loader, name in ((load_nfsp, "nfsp"), (load_deep_cfr, "deep_cfr")):
        pol = loader(tmp_path / name / "kuhn_poker" / "seed0", KUHN)
        probs = pol.action_probabilities(state)
        assert set(probs) == {0, 1} and np.isclose(sum(probs.values()), 1)


def test_write_table_is_utf8(tmp_path):
    from nfsp_deepcfr.experiments.run_headtohead import write_table
    df = build_table(KUHN, {s: {"r": UniformRandom(), "c": AlwaysCall(KUHN)} for s in range(2)}, hands=200)
    write_table(df, tmp_path / "out", "kuhn_poker")
    assert "±".encode("utf-8") in (tmp_path / "out" / "kuhn_poker.md").read_bytes()
    assert (tmp_path / "out" / "kuhn_poker.csv").exists()


def test_deep_cfr_with_layer_norm_round_trips(tmp_path):
    cfg = {"game": "kuhn_poker", "iterations": 1, "num_evals": 1,
           "solver": {"strategy_hidden": [8], "traversals": 5, "advantage_train_steps": 2,
                      "strategy_train_steps": 2, "layer_norm": True}}
    train_dcfr("kuhn_poker", cfg, 0, str(tmp_path))
    pol = load_deep_cfr(tmp_path / "deep_cfr" / "kuhn_poker" / "seed0", KUHN)
    state = KUHN.new_initial_state()
    state.apply_action(0)
    state.apply_action(1)
    assert np.isclose(sum(pol.action_probabilities(state).values()), 1)
