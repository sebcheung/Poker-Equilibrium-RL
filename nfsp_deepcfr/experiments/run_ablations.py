"""One-factor-at-a-time ablations around the main configs (3 seeds each).

Each factor writes to results/ablations/<algo>_<factor>/<label>/<game>/seed<k>/,
with the CSV `method` column set to the setting's label (e.g. "hidden=[16]").

    python -m nfsp_deepcfr.experiments.run_ablations --algo nfsp [--factors hidden anticipatory] [--workers 28]

Leduc (own base config, own levels, shorter runs):
    python -m nfsp_deepcfr.experiments.run_ablations --algo nfsp --config nfsp_deepcfr/configs/nfsp_leduc.yaml \
        --grid "anticipatory=[0.05,0.25,0.5]" --set episodes=1000000
"""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor

import yaml

from nfsp_deepcfr.common import load_config
from nfsp_deepcfr.deep_cfr.train import train as train_deep_cfr
from nfsp_deepcfr.nfsp.train import train as train_nfsp

ALGOS = {
    "nfsp": ("nfsp_deepcfr/configs/nfsp_kuhn.yaml", "agent", train_nfsp, {
        "hidden": [[16], [64], [256]],
        "replay_capacity": [10_000, 50_000, 200_000],
        "reservoir_capacity": [20_000, 200_000, 2_000_000],  # 200k and 2M never fill on Kuhn: identical runs
        "learn_every": [16, 64, 256],          # agent steps between updates (larger = fewer updates)
        "anticipatory": [0.05, 0.1, 0.25, 0.5],
    }),
    "deep_cfr": ("nfsp_deepcfr/configs/deep_cfr_kuhn.yaml", "solver", train_deep_cfr, {
        "advantage_hidden": [[16, 16], [64, 64], [256, 256]],
        "advantage_capacity": [10_000, 100_000, 1_000_000],  # 100k and 1M never fill on Kuhn (~43k samples)
        "advantage_train_steps": [50, 200, 800],
        "traversals": [25, 100, 400],
    }),
}


def jobs_for(algo: str, factors: list[str] | None, seeds: list[int], out: str, overrides: list[str],
             config: str | None = None, levels: dict[str, list] | None = None):
    """`config` replaces the default base config; `levels` replace a factor's grid (e.g. for Leduc)."""
    path, section, _, grid = ALGOS[algo]
    base = load_config(config or path, overrides)
    grid = {**grid, **(levels or {})}
    jobs = []
    for factor in factors or (list(levels) if levels else list(grid)):
        for value in grid[factor]:
            cfg = copy.deepcopy(base)
            cfg[section][factor] = value
            label = f"{factor}={value}".replace(" ", "")
            for s in seeds:
                jobs.append((algo, cfg, s, f"{out}/{algo}_{factor}", label))
    return jobs


def _job(args):
    algo, cfg, seed, out, label = args
    return label, seed, ALGOS[algo][2](cfg["game"], cfg, seed, out, label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=list(ALGOS), required=True)
    ap.add_argument("--factors", nargs="*")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="results/ablations")
    ap.add_argument("--set", nargs="*", default=[], help="overrides applied to the base config")
    ap.add_argument("--config", help="base config (default: the algorithm's Kuhn config)")
    ap.add_argument("--grid", nargs="*", default=[], metavar="FACTOR=[v1,v2]",
                    help="replace a factor's levels; with no --factors only these factors run")
    ap.add_argument("--workers", type=int, default=28)
    args = ap.parse_args()
    levels = {k: yaml.safe_load(v) for k, _, v in (g.partition("=") for g in args.grid)}
    jobs = jobs_for(args.algo, args.factors, args.seeds, args.out, args.set, args.config, levels)
    with ProcessPoolExecutor(args.workers) as pool:
        for label, seed, e in pool.map(_job, jobs):
            print(f"{args.algo} {label} seed {seed}: final exploitability {e:.4f}")


if __name__ == "__main__":
    main()
