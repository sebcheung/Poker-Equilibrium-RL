"""Exploitability figures for the CFR family, alone, next to the neural methods, and against OpenSpiel.

    python -m cfr.experiments.make_figures
"""

import argparse
from pathlib import Path

import pandas as pd

from eval.plotting import load_runs, plot_curves, save_figure
from nfsp_deepcfr.experiments.make_figures import NAMES as NEURAL_NAMES, STYLES as NEURAL_STYLES

OURS = {"cfr": "CFR", "cfr_plus": "CFR+", "mccfr_es": "ES-MCCFR", "mccfr_os": "OS-MCCFR"}
COLORS = {"cfr": "tab:green", "cfr_plus": "tab:red", "mccfr_es": "tab:purple", "mccfr_os": "tab:brown"}
NAMES = ({m: f"{name} (ours)" for m, name in OURS.items()}
         | {f"os_py_{m}": f"{name} (OpenSpiel Python)" for m, name in OURS.items()})
STYLES = ({NAMES[m]: {"color": c} for m, c in COLORS.items()}
          | {NAMES[f"os_py_{m}"]: {"color": c, "linestyle": "--"} for m, c in COLORS.items()}
          | NEURAL_STYLES)
SUFFIX = {"iteration": "iters", "wallclock_s": "time", "nodes_touched": "nodes"}
LABEL = {"iteration": "iterations", "nodes_touched": "game nodes touched"}


def load_cfr_runs(root: str | Path) -> pd.DataFrame:
    """Every finished run under `root` (the runner writes job.json last), joined with its extra.csv."""
    frames = []
    for curve in sorted(Path(root).rglob("curve.csv")):
        if not curve.with_name("job.json").exists():
            continue
        df = pd.read_csv(curve)
        if (extra := curve.with_name("extra.csv")).exists():
            df = df.merge(pd.read_csv(extra), on="iteration", how="left")
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no curve.csv under {root}")
    return pd.concat(frames, ignore_index=True)


def save_figures(df: pd.DataFrame, name: str, out: str | Path, axes: list[str], notes: dict | None = None,
                 legend_outside: bool = False) -> None:
    neural = set(df.method) & {"nfsp", "deep_cfr", "os_nfsp", "os_deep_cfr"}
    df = df.assign(method=df.method.replace(NAMES | NEURAL_NAMES))
    for game in sorted(df.game.unique()):
        for x in axes:
            ax = plot_curves(df, game, x=x, styles=STYLES, title=game + (notes or {}).get(x, ""))
            if x in LABEL and not (x == "iteration" and neural):
                ax.set_xlabel(LABEL[x])
            if legend_outside:
                ax.figure.set_size_inches(ax.figure.get_figwidth() * 1.4, ax.figure.get_figheight())
                ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
            path = Path(out) / f"{name}_{game}_{SUFFIX[x]}.png"
            save_figure(ax, path)
            print(path)


def clip_to(ours: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Our runs, cut at the first checkpoint past where OpenSpiel's run of the same method stopped."""
    last = {(method.removeprefix("os_py_"), game): it
            for (method, game), it in reference.groupby(["method", "game"]).iteration.max().items()}
    kept = []
    for (method, game), run in ours.groupby(["method", "game"]):
        if (method, game) in last:
            past = run.iteration[run.iteration >= last[method, game]]
            kept.append(run[run.iteration <= (past.min() if len(past) else run.iteration.max())])
    return pd.concat(kept, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results/cfr/main")
    ap.add_argument("--neural", default="results/main", help="Sebastian's NFSP and Deep CFR runs")
    ap.add_argument("--verification", default="results/cfr/verification")
    ap.add_argument("--out", default="results/cfr/figures")
    args = ap.parse_args()
    ours = load_cfr_runs(args.main)
    save_figures(ours, "cfr", args.out, ["iteration", "wallclock_s", "nodes_touched"])
    if Path(args.neural).exists():
        both = pd.concat([ours, load_runs(args.neural)], ignore_index=True)
        save_figures(both, "all", args.out, ["iteration", "wallclock_s"],
                     notes={"wallclock_s": " (neural runs timed on another machine)"})
    if Path(args.verification).exists():
        reference = load_cfr_runs(args.verification)
        save_figures(pd.concat([clip_to(ours, reference), reference], ignore_index=True),
                     "verification", args.out, ["iteration"], legend_outside=True)


if __name__ == "__main__":
    main()
