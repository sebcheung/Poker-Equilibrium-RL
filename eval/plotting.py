"""Load run CSVs and plot exploitability curves (mean +/- 95% CI over seeds)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def load_runs(root: str | Path) -> pd.DataFrame:
    """Concatenates every curve.csv under `root`."""
    files = sorted(Path(root).rglob("curve.csv"))
    if not files:
        raise FileNotFoundError(f"no curve.csv under {root}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _band(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """values: [seeds, points] -> mean, CI half-width."""
    n = values.shape[0]
    mean = values.mean(axis=0)
    if n < 2:
        return mean, np.zeros_like(mean)
    return mean, stats.t.ppf(0.975, n - 1) * values.std(axis=0, ddof=1) / np.sqrt(n)


def aggregate(df: pd.DataFrame, x: str, num_points: int = 100) -> pd.DataFrame:
    """Mean/CI of exploitability per x for one (method, game) group.

    For iterations, seeds share checkpoints. For wall-clock they don't, so each
    seed is interpolated (in log space) onto a common grid limited to the range
    every seed covers.
    """
    seeds = sorted(df.seed.unique())
    if x == "iteration":
        piv = df.pivot_table(index="iteration", columns="seed", values="exploitability").dropna()
        grid, vals = piv.index.to_numpy(), piv.to_numpy().T
    else:
        runs = [df[df.seed == s].sort_values(x) for s in seeds]
        lo = max(r[x].iloc[0] for r in runs)
        hi = min(r[x].iloc[-1] for r in runs)
        grid = np.geomspace(max(lo, 1e-3), hi, num_points) if hi > lo else np.array([hi])
        vals = np.stack([np.exp(np.interp(grid, r[x], np.log(np.maximum(r.exploitability, 1e-12)))) for r in runs])
    mean, ci = _band(vals)
    # Log-space band for log-axis plots: geometric mean with a CI that stays positive
    # (values are clamped at 1e-12 so the log is defined).
    log_mean, log_ci = _band(np.log(np.maximum(vals, 1e-12)))
    return pd.DataFrame({x: grid, "mean": mean, "ci": ci, "gmean": np.exp(log_mean),
                         "lo": np.exp(log_mean - log_ci), "hi": np.exp(log_mean + log_ci),
                         "n_seeds": len(seeds)})


def plot_curves(df: pd.DataFrame, game: str, x: str = "iteration", hue: str = "method",
                ax=None, title: str | None = None, styles: dict[str, dict] | None = None, band: bool = True):
    """One line per `hue` value, log-log axes: geometric mean over seeds with a 95% CI band.

    `styles` maps a label to matplotlib line kwargs (color, linestyle) so a method looks the
    same in every figure. `band=False` drops the CI band (overlapping 3-seed bands hide the lines).
    """
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    sub = df[df.game == game]
    for label, grp in sub.groupby(hue, sort=True):
        agg = aggregate(grp, x)
        line, = ax.plot(agg[x], agg["gmean"], label=f"{label} (n={agg.n_seeds.iloc[0]})",
                        **(styles or {}).get(label, {}))
        if band:
            ax.fill_between(agg[x], agg["lo"], agg["hi"], color=line.get_color(), alpha=0.2, linewidth=0)
    ax.set(xscale="log", yscale="log", ylabel="exploitability (NashConv / 2), geo. mean",
           xlabel="iterations (episodes for NFSP)" if x == "iteration" else "wall-clock (s)",
           title=title or game)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    return ax


def save_figure(ax, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)
