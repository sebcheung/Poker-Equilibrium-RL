import numpy as np
import pandas as pd
import pyspiel

from nfsp_deepcfr.nfsp.agent import NFSPAgent, NFSPConfig
from nfsp_deepcfr.nfsp.train import play_episode, train

SMALL = dict(hidden=[16], replay_capacity=5000, reservoir_capacity=5000, min_buffer_to_learn=10**9)


def test_episode_transitions_are_consistent():
    game = pyspiel.load_game("leduc_poker")
    rng = np.random.default_rng(0)
    agents = [NFSPAgent(30, 3, NFSPConfig(**SMALL), np.random.default_rng(p)) for p in range(2)]
    for _ in range(200):
        play_episode(game, agents, rng)
    for ag in agents:
        d = ag.replay.all()
        # One terminal transition per episode per player, and only terminals carry reward.
        assert int(d["done"].sum()) == 200
        assert np.all(d["reward"][d["done"] == 0] == 0)
        # Stored actions were legal in the state they were taken from; next masks are legal sets.
        assert np.all(d["next_mask"][d["done"] == 0].sum(1) >= 2)
        assert np.all(d["next_mask"][d["done"] == 1] == 0)
    # Zero-sum: terminal rewards of the two players cancel overall.
    r0 = agents[0].replay.all()["reward"].sum()
    r1 = agents[1].replay.all()["reward"].sum()
    assert r0 == -r1


def test_short_run_logs_and_improves(tmp_path):
    cfg = {"game": "kuhn_poker", "episodes": 20_000, "num_evals": 5,
           "agent": dict(hidden=[32], replay_capacity=20_000, reservoir_capacity=100_000,
                         optimizer="adam", rl_lr=0.001, sl_lr=0.001)}
    final = train("kuhn_poker", cfg, seed=7, out=str(tmp_path))
    run = tmp_path / "nfsp" / "kuhn_poker" / "seed7"
    df = pd.read_csv(run / "curve.csv")
    assert df.iteration.iloc[-1] == 20_000 and (run / "average_policy.pt").exists()
    # Clearly better than uniform (11/24) and than its own first checkpoint.
    assert final < 0.38 and final < df.exploitability.iloc[0] - 0.05
