import json

import pandas as pd

from nfsp_deepcfr.deep_cfr.train import train


def test_short_run_logs_curve_timing_and_weights(tmp_path):
    cfg = {"game": "kuhn_poker", "iterations": 8, "num_evals": 4,
           "solver": {"traversals": 30, "advantage_train_steps": 50, "strategy_train_steps": 200}}
    final = train("kuhn_poker", cfg, seed=1, out=str(tmp_path))
    run = tmp_path / "deep_cfr" / "kuhn_poker" / "seed1"
    df = pd.read_csv(run / "curve.csv")
    assert df.iteration.iloc[-1] == 8 and df.exploitability.iloc[-1] == float(f"{final:.8g}")
    timing = json.loads((run / "deep_cfr_timing.json").read_text())
    assert timing["strategy_fits"] == len(df) and timing["strategy_samples"] > 0
    assert (run / "strategy_net.pt").exists()
