"""Ablation figures and tables: CFR+ taken apart into its three switches, and OS-MCCFR's exploration epsilon.

    python -m cfr.experiments.make_ablation_figures
"""

import argparse
import re
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from cfr.experiments.make_figures import LABEL, load_cfr_runs
from cfr.experiments.summarize_results import at, spread
from eval.plotting import plot_curves, save_figure

GRID = re.compile(r"cfr_grid_(rm|rmplus)_(sim|alt)_(uniform|linear)")
SETTINGS = list(product(["rm", "rmplus"], ["sim", "alt"], ["uniform", "linear"]))
KNOWN = {("rm", "sim", "uniform"): " (CFR)", ("rmplus", "alt", "linear"): " (CFR+)"}
SWITCHES = [("RM+", "rmplus", "rm"), ("alternating", "alt", "sim"), ("linear averaging", "linear", "uniform")]
EPSILON = re.compile(r"mccfr_os_eps(\d)(\d)")


def grid_label(method: str) -> str:
    rm, updates, averaging = GRID.fullmatch(method).groups()
    return f"{'RM+' if rm == 'rmplus' else 'RM'}, {updates}, {averaging}" + KNOWN.get((rm, updates, averaging), "")


def grid_styles() -> dict[str, dict]:
    colors = {("rm", "uniform"): "tab:green", ("rm", "linear"): "tab:olive",
              ("rmplus", "uniform"): "tab:blue", ("rmplus", "linear"): "tab:red"}
    return {grid_label(f"cfr_grid_{rm}_{updates}_{averaging}"):
            {"color": colors[rm, averaging], "linestyle": "-" if updates == "alt" else "--"}
            for rm, updates, averaging in SETTINGS}


def epsilon(method: str) -> str:
    return ".".join(EPSILON.fullmatch(method).groups())


def grid_table(df: pd.DataFrame) -> list[str]:
    """Each setting at the nodes every run reached, and how much each switch changes exploitability there."""
    finals = df.sort_values("iteration").groupby("method").tail(1).set_index("method")
    nodes = finals.nodes_touched.min()
    value = {method: at(run, "nodes_touched", nodes) for method, run in df.groupby("method")}
    lines = [f"Average policy at {nodes:.3g} nodes (the most every setting reached), and the current policy at the "
             "end of each run:", ""]
    missing = [grid_label("cfr_grid_" + "_".join(s)) for s in SETTINGS if "cfr_grid_" + "_".join(s) not in value]
    if missing:
        lines += [f"Missing settings: {'; '.join(missing)}.", ""]
    lines += ["| RM, updates, averaging | iterations | average policy | current policy |", "|---|---|---|---|"]
    for method in sorted(value, key=value.get):
        lines.append(f"| {grid_label(method)} | {int(finals.iteration[method]):,} | {value[method]:.3g} | "
                     f"{finals.current_exploitability[method]:.3g} |")
    lines += ["", "Effect of each switch: the geometric mean, over the settings of the other two, of the average "
              "policy's exploitability with the switch on divided by off (below 1 means it helps), then that ratio "
              "at each setting of the other two, since a switch can help in one and hurt in another:", ""]
    for i, (name, on, off) in enumerate(SWITCHES):
        ratios = {}
        for method in value:
            parts = list(GRID.fullmatch(method).groups())
            if parts[i] != on:
                continue
            parts[i] = off
            pair = "cfr_grid_" + "_".join(parts)
            if pair in value:
                others = ["RM+" if parts[0] == "rmplus" else "RM", parts[1], parts[2]]
                del others[i]
                ratios[" ".join(others)] = value[method] / value[pair]
        effect = f"{np.exp(np.mean(np.log(list(ratios.values())))):.3g}" if ratios else "-"
        line = f"- {name}: {effect}"
        if len(ratios) < 4:
            line += f" (from {len(ratios)} of 4 pairs)"
        for other, ratio in sorted(ratios.items()):
            line += f"; {other} {ratio:.2g}"
        lines.append(line)
    return lines


def reproducibility(default: pd.DataFrame, main: pd.DataFrame | None) -> str:
    """Whether epsilon 0.6 retraced the main OS-MCCFR runs with the same seeds."""
    if main is None or not len(main[main.method == "mccfr_os"]):
        return "Reproducibility: not checked, no main OS-MCCFR runs."
    merged = default.merge(main[main.method == "mccfr_os"], on=["game", "seed", "iteration"])
    if not len(merged):
        return "Reproducibility: not checked, no checkpoints in common with the main OS-MCCFR runs."
    expl = (merged.exploitability_x - merged.exploitability_y).abs().max()
    nodes = (merged.nodes_touched_x - merged.nodes_touched_y).abs().max()
    verdict = ("identical" if expl == 0 and nodes == 0
               else f"differ by up to {expl:.3g} in exploitability and {nodes:g} nodes")
    return (f"Reproducibility: against the main OS-MCCFR runs with the same seeds ({merged.seed.nunique()} seeds, "
            f"{len(merged)} checkpoints), epsilon 0.6 runs are {verdict}.")


def epsilon_table(df: pd.DataFrame, main: pd.DataFrame | None) -> list[str]:
    finals = df.sort_values("iteration").groupby(["method", "seed"]).tail(1)
    nodes = finals.nodes_touched.min()
    lines = [f"Final exploitability, and at {nodes:.3g} nodes (the most every run reached); geometric mean over "
             "seeds, with the standard deviation of log10 in brackets:", "",
             "| epsilon | seeds | iterations | nodes / iter | final | at matched nodes |",
             "|---|---|---|---|---|---|"]
    for method, g in sorted(df.groupby("method"), key=lambda item: item[0]):
        last = finals[finals.method == method]
        lines.append(f"| {epsilon(method)} | {last.seed.nunique()} | {int(last.iteration.max()):,} | "
                     f"{(last.nodes_touched / last.iteration).mean():.3g} | {spread(last.exploitability)} | "
                     f"{spread([at(run, 'nodes_touched', nodes) for _, run in g.groupby('seed')])} |")
    default = df[df.method == "mccfr_os_eps06"]
    if len(default):
        lines += ["", reproducibility(default, main)]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablations", default="results/cfr/ablations")
    ap.add_argument("--main", default="results/cfr/main", help="to check that epsilon 0.6 reproduces the main runs")
    ap.add_argument("--out", default="results/cfr/figures")
    ap.add_argument("--table", default="results/cfr/ablations.md")
    args = ap.parse_args()
    df = load_cfr_runs(args.ablations)
    main_runs = load_cfr_runs(args.main) if Path(args.main).exists() else None
    lines = ["# CFR family: ablations", ""]
    grid, eps = df[df.method.str.fullmatch(GRID)], df[df.method.str.fullmatch(EPSILON)]
    for game in sorted(df.game.unique()):
        g = grid[grid.game == game]
        if len(g):
            lines += [f"## CFR+ taken apart: {game}", "", *grid_table(g), ""]
            labelled = g.assign(method=g.method.map(grid_label))
            for column, policy in [("exploitability", "average"), ("current_exploitability", "current")]:
                data = labelled.assign(exploitability=labelled[column]).dropna(subset=["exploitability"])
                ax = plot_curves(data, game, x="nodes_touched", styles=grid_styles(), band=False,
                                 title=f"{game}: {policy} policy")
                ax.set_xlabel(LABEL["nodes_touched"])
                save_figure(ax, Path(args.out) / f"ablation_cfr_grid_{game}_{policy}.png")
        e = eps[eps.game == game]
        if len(e):
            game_main = None if main_runs is None else main_runs[main_runs.game == game]
            lines += [f"## OS-MCCFR exploration: {game}", "", *epsilon_table(e, game_main), ""]
            labelled = e.assign(method=e.method.map(lambda method: f"ε = {epsilon(method)}"))
            for x, suffix in [("nodes_touched", "nodes"), ("iteration", "iters")]:
                ax = plot_curves(labelled, game, x=x)
                ax.set_xlabel(LABEL[x])
                save_figure(ax, Path(args.out) / f"ablation_os_epsilon_{game}_{suffix}.png")
    text = "\n".join(lines)
    Path(args.table).parent.mkdir(parents=True, exist_ok=True)
    Path(args.table).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
