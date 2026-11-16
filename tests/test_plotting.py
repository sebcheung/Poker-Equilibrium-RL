"""Aggregation over seeds and curve plotting."""

import pandas as pd
import pytest

from eval.logger import RunLogger
from eval.plotting import aggregate, load_runs, plot_curves, save_figure


def _synthetic(method, seeds=3):
    rows = []
    for s in range(seeds):
        for i, it in enumerate([1, 10, 100, 1000]):
            rows.append({"method": method, "game": "kuhn_poker", "seed": s, "iteration": it,
                         "wallclock_s": (i + 1) * (1 + 0.1 * s), "exploitability": (1 + 0.05 * s) / it})
    return pd.DataFrame(rows)


def test_aggregate_over_iterations():
    agg = aggregate(_synthetic("a"), "iteration")
    assert agg.iteration.tolist() == [1, 10, 100, 1000]
    assert agg["mean"].iloc[0] == pytest.approx(1.05) and (agg.ci > 0).all()


def test_log_band_stays_positive_with_high_variance():
    df = pd.DataFrame({"method": "m", "game": "g", "seed": [0, 1, 2], "iteration": 1,
                       "wallclock_s": 1.0, "exploitability": [1.0, 1e-3, 0.5]})
    agg = aggregate(df, "iteration")
    assert agg["mean"].iloc[0] - agg.ci.iloc[0] < 0  # arithmetic band would cross zero
    assert 0 < agg.lo.iloc[0] < agg.gmean.iloc[0] < agg.hi.iloc[0]
    assert agg.gmean.iloc[0] == pytest.approx((1.0 * 1e-3 * 0.5) ** (1 / 3))


def test_aggregate_over_time_uses_common_range():
    agg = aggregate(_synthetic("a"), "wallclock_s")
    # Slowest seed starts at 1.2 s, fastest ends at 4.0 s.
    assert agg.wallclock_s.min() == pytest.approx(1.2) and agg.wallclock_s.max() == pytest.approx(4.0)


def test_load_and_plot_round_trip(tmp_path):
    for s in range(2):
        with RunLogger(tmp_path / "runs", "m", "kuhn_poker", s, {}) as log:
            for it in (1, 10, 100):
                log.log(it, 1 / it, wallclock_s=it * 0.01 * (s + 1))
    df = load_runs(tmp_path / "runs")
    assert len(df) == 6
    for x in ("iteration", "wallclock_s"):
        save_figure(plot_curves(df, "kuhn_poker", x=x), tmp_path / f"{x}.png")
        assert (tmp_path / f"{x}.png").stat().st_size > 0


def test_styles_fix_color_and_linestyle_per_label(tmp_path):
    df = pd.concat([_synthetic("a"), _synthetic("b")])
    ax = plot_curves(df, "kuhn_poker", styles={"a": {"color": "tab:red", "linestyle": "--"}})
    lines = {l.get_label().split(" (")[0]: l for l in ax.get_lines()}
    assert lines["a"].get_color() == "tab:red" and lines["a"].get_linestyle() == "--"
    assert lines["b"].get_color() != "tab:red"
    save_figure(ax, tmp_path / "fig.png")


def test_band_can_be_dropped():
    from matplotlib.collections import PolyCollection
    with_band = plot_curves(_synthetic("a"), "kuhn_poker")
    without = plot_curves(_synthetic("a"), "kuhn_poker", band=False)
    has_band = lambda ax: any(isinstance(c, PolyCollection) for c in ax.collections)
    assert has_band(with_band) and not has_band(without) and len(without.get_lines()) == 1
