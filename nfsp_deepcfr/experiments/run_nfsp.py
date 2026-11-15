"""Train NFSP for several seeds in parallel processes.

    python -m nfsp_deepcfr.experiments.run_nfsp --config nfsp_deepcfr/configs/nfsp_kuhn.yaml \
        --seeds 0 1 2 3 4 --out results/main [--set episodes=100000 agent.anticipatory=0.2]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

from nfsp_deepcfr.common import load_config
from nfsp_deepcfr.nfsp.train import train


def _job(args):
    game, cfg, seed, out, method = args
    return seed, train(game, cfg, seed, out, method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/main")
    ap.add_argument("--method", default="nfsp", help="method label in the CSV (e.g. for ablations)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, key=value")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    jobs = [(cfg["game"], cfg, s, args.out, args.method) for s in args.seeds]
    with ProcessPoolExecutor(args.workers or len(jobs)) as pool:
        for seed, expl in pool.map(_job, jobs):
            print(f"{cfg['game']} {args.method} seed {seed}: final exploitability {expl:.4f}")


if __name__ == "__main__":
    main()
