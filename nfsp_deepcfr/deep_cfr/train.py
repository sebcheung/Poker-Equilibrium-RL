"""Deep CFR training loop. One iteration = K traversals per player + advantage-net retraining.

At each checkpoint the strategy network is trained from scratch on the strategy
reservoir and evaluated. That fit happens inside `log.evaluating()`, so it is not
counted in wall-clock (it would otherwise scale with how often we evaluate);
its total cost is recorded separately in `deep_cfr_timing.json`.
"""

import json
import time

import numpy as np
import pyspiel
import torch

from eval.exploitability import exploitability
from eval.logger import RunLogger
from nfsp_deepcfr.common import checkpoints, seed_everything
from nfsp_deepcfr.deep_cfr.solver import DeepCFRConfig, DeepCFRSolver
from nfsp_deepcfr.nfsp.policy import NetworkPolicy


def train(game_name: str, cfg: dict, seed: int, out: str, method: str = "deep_cfr") -> float:
    torch.set_num_threads(1)
    seed_everything(seed)
    game = pyspiel.load_game(game_name)
    solver = DeepCFRSolver(game, DeepCFRConfig(**cfg.get("solver", {})), np.random.default_rng(seed))
    iterations = int(cfg["iterations"])
    evals = set(checkpoints(iterations, cfg.get("num_evals", 15)))
    expl, strategy_fit_s = float("nan"), 0.0
    with RunLogger(out, method, game_name, seed, cfg) as log:
        for it in range(1, iterations + 1):
            solver.iterate()
            if it in evals:
                with log.evaluating():
                    t0 = time.perf_counter()
                    solver.train_strategy_network()
                    strategy_fit_s += time.perf_counter() - t0
                    expl = exploitability(game, NetworkPolicy([solver.strategy_net] * 2, game.num_distinct_actions()))
                log.log(it, expl)
        torch.save(solver.strategy_net.state_dict(), log.dir / "strategy_net.pt")
        (log.dir / "deep_cfr_timing.json").write_text(json.dumps(
            {"training_s": log.elapsed, "strategy_fit_s_total": strategy_fit_s,
             "strategy_fits": len(evals), "advantage_samples": [len(m) for m in solver.adv_mem],
             "strategy_samples": len(solver.strat_mem)}, indent=2))
    return expl
