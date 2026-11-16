"""Exploitability-vs-iterations and -vs-time figures for one or more result folders.

    python -m nfsp_deepcfr.experiments.make_figures results/reference [results/main ...] --out results/figures
"""

import argparse

import pandas as pd

from eval.plotting import load_runs, plot_curves, save_figure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--name", default=None, help="figure name prefix (default: last root's folder name)")
    args = ap.parse_args()
    df = pd.concat([load_runs(r) for r in args.roots], ignore_index=True)
    name = args.name or args.roots[-1].rstrip("/\\").split("/")[-1].split("\\")[-1]
    for game in sorted(df.game.unique()):
        for x in ("iteration", "wallclock_s"):
            path = f"{args.out}/{name}_{game}_{'iters' if x == 'iteration' else 'time'}.png"
            save_figure(plot_curves(df, game, x=x), path)
            print(path)


if __name__ == "__main__":
    main()
