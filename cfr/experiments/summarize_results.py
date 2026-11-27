"""Tables for the CFR main runs: cost per iteration, exploitability at matched cost, and cost to reach a target.

    python -m cfr.experiments.summarize_results
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cfr.experiments.make_figures import NAMES, load_cfr_runs
from eval.plotting import aggregate

TARGETS = [0.1, 0.01, 0.001]
UNITS = {"iteration": "iterations", "wallclock_s": "s", "nodes_touched": "nodes"}
AXIS = {"iteration": "Iterations", "wallclock_s": "Wall-clock seconds", "nodes_touched": "Nodes touched"}


def at(run: pd.DataFrame, x: str, value: float) -> float:
    """Exploitability at `value` on axis `x`, interpolated in log-log; NaN outside the run."""
    run = run.sort_values(x)
    xs, ys = run[x].to_numpy(float), np.maximum(run.exploitability.to_numpy(float), 1e-12)
    if not xs[0] <= value <= xs[-1]:
        return np.nan
    return float(np.exp(np.interp(np.log(value), np.log(xs), np.log(ys))))


def reach(agg: pd.DataFrame, x: str, target: float) -> float:
    """Where the geometric-mean curve first reaches `target`; NaN if it never does."""
    xs, ys = agg[x].to_numpy(float), agg.gmean.to_numpy(float)
    below = np.flatnonzero(ys <= target)
    if not len(below):
        return np.nan
    i = below[0]
    if i == 0:
        return xs[0]
    t = np.log(target / ys[i - 1]) / np.log(ys[i] / ys[i - 1])
    return float(xs[i - 1] * (xs[i] / xs[i - 1]) ** t)


def spread(values) -> str:
    """Geometric mean (sd of log10), or a dash if any value is missing."""
    values = np.asarray(values, float)
    if not len(values) or np.isnan(values).any():
        return "-"
    logs = np.log10(np.maximum(values, 1e-12))
    sd = f" ({logs.std(ddof=1):.2f})" if len(values) > 1 else ""
    return f"{10 ** logs.mean():.3g}{sd}"


def matched_points(sub: pd.DataFrame, x: str) -> list[float]:
    """Three decades below the shortest run's final cost, and that cost, so every run reaches each one."""
    smallest = sub.groupby(["method", "seed"])[x].max().min()
    top = math.floor(math.log10(smallest))
    return [10.0 ** k for k in range(top - 2, top + 1) if 10.0 ** k < smallest] + [float(smallest)]


def fmt(value: float, x: str) -> str:
    if np.isnan(value):
        return "-"
    return f"{round(value):,}" if x == "iteration" else f"{value:.3g}"


def tables(df: pd.DataFrame) -> str:
    lines = []
    for game, sub in df.groupby("game", sort=True):
        groups = [(method, sub[sub.method == method]) for method in NAMES if method in set(sub.method)]
        sub = sub[sub.method.isin(NAMES)]
        lines += [f"## {game}", "", "| method | seeds | iterations | train (s) | ms / iter | nodes / iter | final |",
                  "|---|---|---|---|---|---|---|"]
        for method, g in groups:
            last = g.sort_values("iteration").groupby("seed").tail(1)
            lines.append(f"| {NAMES[method]} | {last.seed.nunique()} | {int(last.iteration.max()):,} | "
                         f"{last.wallclock_s.mean():.0f} | {1000 * (last.wallclock_s / last.iteration).mean():.3g} | "
                         f"{(last.nodes_touched / last.iteration).mean():.3g} | {spread(last.exploitability)} |")
        for x in ("wallclock_s", "nodes_touched"):
            points = matched_points(sub, x)
            lines += ["", f"Exploitability at matched {AXIS[x].lower()}:", "",
                      "| method | " + " | ".join(f"{p:.3g} {UNITS[x]}" for p in points) + " |",
                      "|---" * (len(points) + 1) + "|"]
            for method, g in groups:
                cells = [spread([at(run, x, p) for _, run in g.groupby("seed")]) for p in points]
                lines.append(f"| {NAMES[method]} | " + " | ".join(cells) + " |")
        for x in UNITS:
            lines += ["", f"{AXIS[x]} to reach a target (geometric-mean curve over seeds):", "",
                      "| method | " + " | ".join(f"{t:g}" for t in TARGETS) + " |", "|---" * (len(TARGETS) + 1) + "|"]
            for method, g in groups:
                agg = aggregate(g, x)
                lines.append(f"| {NAMES[method]} | " + " | ".join(fmt(reach(agg, x, t), x) for t in TARGETS) + " |")
        lines.append("")
    note = ("Exploitability cells are the geometric mean over seeds, with the standard deviation of log10 over seeds "
            "in brackets. Matched costs are chosen so that every run reaches them. A dash in the last tables means "
            "the curve never got down to that target.")
    return "\n".join(["# CFR family: main runs", "", note, "", *lines])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results/cfr/main")
    ap.add_argument("--out", default="results/cfr/summary.md")
    args = ap.parse_args()
    text = tables(load_cfr_runs(args.main))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
