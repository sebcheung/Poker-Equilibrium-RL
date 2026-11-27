"""Round robin of the CFR family's final agents, Sebastian's NFSP and Deep CFR, and two fixed baselines.

    python -m cfr.experiments.run_headtohead --game leduc_poker --hands 20000
"""

import argparse
from pathlib import Path

import pyspiel

from cfr.experiments.run_cfr import load_policy
from eval.policy import AlwaysCall, UniformRandom
from nfsp_deepcfr.experiments.run_headtohead import build_table, load_deep_cfr, load_nfsp, write_table

OURS = {"cfr": "cfr", "cfr_plus": "cfr+", "mccfr_es": "es_mccfr", "mccfr_os": "os_mccfr"}
DETERMINISTIC = {"cfr", "cfr_plus"}  # ran once, so that run plays for every seed


def agents(game: pyspiel.Game, seed: int, cfr_runs: Path, neural_runs: Path) -> dict:
    name = game.get_type().short_name
    found = {}
    for method, label in OURS.items():
        run_seed = 0 if method in DETERMINISTIC else seed
        found[label] = load_policy(cfr_runs / method / name / f"seed{run_seed}", game)
    return found | {
        "nfsp": load_nfsp(neural_runs / "nfsp" / name / f"seed{seed}", game),
        "deep_cfr": load_deep_cfr(neural_runs / "deep_cfr" / name / f"seed{seed}", game),
        "random": UniformRandom(), "always_call": AlwaysCall(game),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="kuhn_poker")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--hands", type=int, default=50_000, help="per pair and seed")
    ap.add_argument("--cfr-runs", default="results/cfr/main")
    ap.add_argument("--neural-runs", default="results/main", help="Sebastian's NFSP and Deep CFR runs")
    ap.add_argument("--out", default="results/cfr/headtohead")
    args = ap.parse_args(argv)
    game = pyspiel.load_game(args.game)
    per_seed = {s: agents(game, s, Path(args.cfr_runs), Path(args.neural_runs)) for s in args.seeds}
    df = build_table(game, per_seed, args.hands)
    write_table(df, Path(args.out), args.game)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
