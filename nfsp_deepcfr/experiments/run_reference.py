"""Exact tabular reference curves from OpenSpiel's built-in CFR / CFR+ (C++).

Stand-in for Jonathan's CFR family when it is not available. These solvers are
deterministic, so one run per game suffices. Wall-clock here is C++ speed and is
not comparable with our Python implementations; use the iteration axis.

    python -m nfsp_deepcfr.experiments.run_reference --games kuhn_poker leduc_poker
"""

import argparse

import pyspiel

from eval.exploitability import exploitability
from eval.logger import RunLogger
from nfsp_deepcfr.common import checkpoints

SOLVERS = {"os_cfr": pyspiel.CFRSolver, "os_cfr_plus": pyspiel.CFRPlusSolver}
DEFAULT_ITERS = {"kuhn_poker": 10_000, "leduc_poker": 2_000}


def run(game_name: str, method: str, iterations: int, out: str, num_evals: int = 40) -> float:
    game = pyspiel.load_game(game_name)
    solver = SOLVERS[method](game)
    cfg = {"solver": method, "iterations": iterations, "implementation": "open_spiel C++"}
    evals = set(checkpoints(iterations, num_evals))
    with RunLogger(out, method, game_name, 0, cfg) as log:
        for it in range(1, iterations + 1):
            solver.evaluate_and_update_policy()
            if it in evals:
                with log.evaluating():
                    e = exploitability(game, solver.average_policy())
                log.log(it, e)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=list(DEFAULT_ITERS))
    ap.add_argument("--methods", nargs="+", default=list(SOLVERS))
    ap.add_argument("--iterations", type=int, help="override per-game defaults")
    ap.add_argument("--out", default="results/reference")
    args = ap.parse_args()
    for g in args.games:
        for m in args.methods:
            e = run(g, m, args.iterations or DEFAULT_ITERS[g], args.out)
            print(f"{g} {m}: final exploitability {e:.6f}")


if __name__ == "__main__":
    main()
