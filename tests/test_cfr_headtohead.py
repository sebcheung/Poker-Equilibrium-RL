"""The CFR head-to-head: our saved agents against Sebastian's NFSP and Deep CFR runs and the baselines."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyspiel
import pytest
import yaml

from cfr.experiments import run_cfr, run_headtohead

ROOT = Path(run_cfr.__file__).resolve().parents[2]
SWITCHES = ["regret_matching_plus", "alternating_updates", "linear_averaging"]
SOLVERS = {
    "cfr": {"type": "full_tree", **dict.fromkeys(SWITCHES, False)},
    "cfr_plus": {"type": "full_tree", **dict.fromkeys(SWITCHES, True)},
    "mccfr_es": {"type": "external_sampling"},
    "mccfr_os": {"type": "outcome_sampling", "epsilon": 0.6},
}


def _train(tmp_path) -> Path:
    paths = []
    for method, solver in SOLVERS.items():
        seeds = [0] if solver["type"] == "full_tree" else [0, 1]
        cfg = {"method": method, "game": "kuhn_poker", "iterations": 200, "num_evals": 5, "seeds": seeds,
               "solver": solver}
        paths.append(tmp_path / f"{method}.yaml")
        paths[-1].write_text(yaml.safe_dump(cfg))
    run_cfr.main(["--config", *map(str, paths), "--out", str(tmp_path / "cfr")])
    return tmp_path / "cfr"


def test_round_robin_of_every_pair(tmp_path):
    cfr_runs = _train(tmp_path)
    run_headtohead.main(["--seeds", "0", "1", "--hands", "200", "--cfr-runs", str(cfr_runs),
                         "--neural-runs", str(ROOT / "results" / "main"), "--out", str(tmp_path / "out")])
    df = pd.read_csv(tmp_path / "out" / "kuhn_poker.csv")
    names = ["cfr", "cfr+", "es_mccfr", "os_mccfr", "nfsp", "deep_cfr", "random", "always_call"]
    assert len(df) == len(names) * (len(names) - 1) // 2 and set(df.agent) | set(df.opponent) == set(names)
    assert (df.seeds == 2).all() and (df.hands_per_seed == 200).all()
    assert df.set_index(["agent", "opponent"]).exact["cfr+", "random"] > 0
    assert (tmp_path / "out" / "kuhn_poker.md").exists()


def test_seed_k_plays_seed_k_and_deterministic_methods_their_one_run(tmp_path):
    cfr_runs, game = _train(tmp_path), pyspiel.load_game("kuhn_poker")
    neural = ROOT / "results" / "main"
    second = run_headtohead.agents(game, 1, cfr_runs, neural)
    own = run_cfr.load_policy(cfr_runs / "mccfr_os" / "kuhn_poker" / "seed1", game)
    first_cfr_plus = run_cfr.load_policy(cfr_runs / "cfr_plus" / "kuhn_poker" / "seed0", game)
    assert np.array_equal(second["os_mccfr"].action_probability_array, own.action_probability_array)
    assert np.array_equal(second["cfr+"].action_probability_array, first_cfr_plus.action_probability_array)
    with pytest.raises(FileNotFoundError):  # MCCFR seed 2 never ran
        run_headtohead.agents(game, 2, cfr_runs, neural)
