"""Ablation figures and summary tables from results/ablations (one panel per factor).

    python -m nfsp_deepcfr.experiments.make_ablation_figures --algo nfsp --game kuhn_poker

Writes <out>/ablation_<algo>_<game>_{iters,time}.png and <out>/ablation_<algo>_<game>.md.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from eval.plotting import load_runs, plot_curves, save_figure


def load_factors(root: str | Path, algo: str, game: str) -> dict[str, pd.DataFrame]:
    """{factor: runs} for every results/ablations/<algo>_<factor> folder that has this game."""
    out = {}
    for d in sorted(Path(root).glob(f"{algo}_*")):
        df = load_runs(d)
        if (df.game == game).any():
            out[d.name.removeprefix(f"{algo}_")] = df[df.game == game]
    return out


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per setting, mean over seeds: final exploitability (and its sd), best checkpoint, training time."""
    rows = []
    for setting, g in df.groupby("method", sort=False):
        final = g[g.iteration == g.iteration.max()]
        rows.append({"setting": setting, "final": final.exploitability.mean(),
                     "final_sd": final.exploitability.std(ddof=1),
                     "best_checkpoint": g.groupby("seed").exploitability.min().mean(),
                     "train_s": final.wallclock_s.mean(), "seeds": g.seed.nunique()})
    return pd.DataFrame(rows)


def to_markdown(factors: dict[str, pd.DataFrame]) -> str:
    lines = []
    for factor, df in factors.items():
        lines += [f"### {factor}", "", "| setting | final | sd | best checkpoint | train (s) | seeds |",
                  "|---|---|---|---|---|---|"]
        for r in summarize(df).itertuples():
            lines.append(f"| {r.setting} | {r.final:.4f} | {r.final_sd:.4f} | {r.best_checkpoint:.4f} "
                         f"| {r.train_s:.0f} | {r.seeds} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["nfsp", "deep_cfr"], required=True)
    ap.add_argument("--game", default="kuhn_poker")
    ap.add_argument("--root", default="results/ablations")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    factors = load_factors(args.root, args.algo, args.game)
    if not factors:
        raise SystemExit(f"no {args.algo} ablations for {args.game} under {args.root}")
    stem = f"{args.out}/ablation_{args.algo}_{args.game}"
    for x, suffix in (("iteration", "iters"), ("wallclock_s", "time")):
        fig, axes = plt.subplots(1, len(factors), figsize=(4.2 * len(factors), 3.8), sharey=True, squeeze=False)
        for ax, (factor, df) in zip(axes[0], factors.items()):
            plot_curves(df, args.game, x=x, ax=ax, title=factor, band=False)  # spread is in the .md table
        save_figure(axes[0][0], f"{stem}_{suffix}.png")
        print(f"{stem}_{suffix}.png")
    Path(f"{stem}.md").write_text(to_markdown(factors), encoding="utf-8")
    print(f"{stem}.md")


if __name__ == "__main__":
    main()
