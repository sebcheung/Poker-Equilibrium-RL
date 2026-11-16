"""Verification only: OpenSpiel's built-in PyTorch Deep CFR with our config's hyperparameters.

OpenSpiel has one `memory_capacity`; `advantage_capacity` is used for both buffers.
Replicates its `solve()` loop so the average strategy can be fitted and evaluated
at the same checkpoints as ours (the strategy fit is excluded from wall-clock).

    python -m nfsp_deepcfr.experiments.run_os_deep_cfr --config nfsp_deepcfr/configs/deep_cfr_kuhn.yaml --seeds 0 1 2
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import pyspiel
import torch
from open_spiel.python.pytorch import deep_cfr as os_dcfr

from eval.exploitability import exploitability
from eval.logger import RunLogger
from nfsp_deepcfr.common import checkpoints, load_config, seed_everything


def train(cfg: dict, seed: int, out: str) -> float:
    torch.set_num_threads(1)
    seed_everything(seed)
    game = pyspiel.load_game(cfg["game"])
    s = cfg["solver"]
    solver = os_dcfr.DeepCFRSolver(
        game, policy_network_layers=tuple(s["strategy_hidden"]),
        advantage_network_layers=tuple(s["advantage_hidden"]), num_iterations=1,
        num_traversals=s["traversals"], learning_rate=s["lr"],
        batch_size_advantage=s["batch_size"], batch_size_strategy=s["batch_size"],
        memory_capacity=s["advantage_capacity"], policy_network_train_steps=s["strategy_train_steps"],
        advantage_network_train_steps=s["advantage_train_steps"], seed=seed)
    iterations = int(cfg["iterations"])
    evals = set(checkpoints(iterations, cfg.get("num_evals", 15)))
    expl = float("nan")
    with RunLogger(out, "os_deep_cfr", cfg["game"], seed, cfg) as log:
        for it in range(1, iterations + 1):
            for p in range(game.num_players()):
                for _ in range(solver._num_traversals):
                    solver._traverse_game_tree(solver._root_node, p)
                solver._reinitialize_advantage_network(p)
                solver._learn_advantage_network(p)
            solver._iteration += 1
            if it in evals:
                with log.evaluating():
                    solver._reinitialize_policy_network()
                    solver._learn_strategy_network()
                    expl = exploitability(game, solver)
                log.log(it, expl)
    return expl


def _job(args):
    cfg, seed, out = args
    return seed, train(cfg, seed, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="results/verification")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    with ProcessPoolExecutor(len(args.seeds)) as pool:
        for seed, e in pool.map(_job, [(cfg, s, args.out) for s in args.seeds]):
            print(f"{cfg['game']} os_deep_cfr seed {seed}: final exploitability {e:.4f}")


if __name__ == "__main__":
    main()
