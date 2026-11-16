"""One table per game from result folders: final and best-checkpoint exploitability, training time, seeds.

    python -m nfsp_deepcfr.experiments.summarize_results results/reference results/main results/verification
"""

import argparse
from pathlib import Path

import pandas as pd

from eval.plotting import load_runs
from nfsp_deepcfr.experiments.make_ablation_figures import summarize
from nfsp_deepcfr.experiments.make_figures import NAMES


def to_markdown(df: pd.DataFrame) -> str:
    sd = lambda v: "-" if pd.isna(v) else f"{v:.4f}"   # a single seed has no sd
    lines = []
    for game in sorted(df.game.unique()):
        lines += [f"### {game}", "", "| method | iterations | final | sd | best checkpoint | train (s) | seeds |",
                  "|---|---|---|---|---|---|---|"]
        sub = df[df.game == game]
        for method, g in sub.groupby("method", sort=False):
            r = summarize(g).iloc[0]
            lines.append(f"| {NAMES.get(method, method)} | {int(g.iteration.max()):,} | {r.final:.4f} | "
                         f"{sd(r.final_sd)} | {r.best_checkpoint:.4f} | {r.train_s:.0f} | {int(r.seeds)} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", default="results/summary.md")
    args = ap.parse_args()
    df = pd.concat([load_runs(r) for r in args.roots], ignore_index=True)
    text = to_markdown(df)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
