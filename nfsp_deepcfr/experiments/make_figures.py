"""Exploitability-vs-iterations and -vs-time figures for one or more result folders.

    python -m nfsp_deepcfr.experiments.make_figures results/reference results/main --name main
    python -m nfsp_deepcfr.experiments.make_figures results/main results/verification --name verification

Methods get readable names and a fixed colour; OpenSpiel's implementations are dashed in
the colour of ours. OpenSpiel CFR runs in C++, so compare it on the iteration axis only.
"""

import argparse
from pathlib import Path

import pandas as pd

from eval.plotting import load_runs, plot_curves, save_figure

NAMES = {
    "os_cfr": "CFR (OpenSpiel C++)", "os_cfr_plus": "CFR+ (OpenSpiel C++)",
    "nfsp": "NFSP (ours)", "deep_cfr": "Deep CFR (ours)",
    "os_nfsp": "NFSP (OpenSpiel)", "os_deep_cfr": "Deep CFR (OpenSpiel)",
}
STYLES = {
    NAMES["os_cfr"]: {"color": "tab:gray"}, NAMES["os_cfr_plus"]: {"color": "black"},
    NAMES["nfsp"]: {"color": "tab:blue"}, NAMES["os_nfsp"]: {"color": "tab:blue", "linestyle": "--"},
    NAMES["deep_cfr"]: {"color": "tab:orange"}, NAMES["os_deep_cfr"]: {"color": "tab:orange", "linestyle": "--"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--name", default=None, help="figure name prefix (default: last root's folder name)")
    args = ap.parse_args()
    df = pd.concat([load_runs(r) for r in args.roots], ignore_index=True)
    df["method"] = df.method.replace(NAMES)
    name = args.name or Path(args.roots[-1]).name
    for game in sorted(df.game.unique()):
        for x in ("iteration", "wallclock_s"):
            path = f"{args.out}/{name}_{game}_{'iters' if x == 'iteration' else 'time'}.png"
            save_figure(plot_curves(df, game, x=x, styles=STYLES), path)
            print(path)


if __name__ == "__main__":
    main()
