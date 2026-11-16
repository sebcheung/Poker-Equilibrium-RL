import sys

import pandas as pd
import pytest

from eval.logger import RunLogger
from nfsp_deepcfr.experiments import make_ablation_figures, make_figures


def write_runs(root, method, game, level, seeds=(0, 1)):
    """Synthetic curves: exploitability 1/iteration scaled by `level`, wall-clock proportional to iteration."""
    for s in seeds:
        with RunLogger(root, method, game, s, {"level": level}) as log:
            for it in (1, 10, 100):
                log.log(it, level / it * (1 + 0.1 * s), wallclock_s=0.01 * it * (s + 1))


def test_summarize_reports_final_best_checkpoint_and_time(tmp_path):
    write_runs(tmp_path, "a=1", "kuhn_poker", level=1.0)
    df = pd.concat([pd.read_csv(p) for p in tmp_path.rglob("curve.csv")])
    row = make_ablation_figures.summarize(df).iloc[0]
    assert row.setting == "a=1" and row.seeds == 2
    assert row.final == pytest.approx((0.01 + 0.011) / 2)       # iteration 100, mean of both seeds
    assert row.best_checkpoint == row.final                      # curves only improve
    assert row.train_s == pytest.approx((1.0 + 2.0) / 2)


def test_ablation_figures_one_panel_per_factor_and_only_the_requested_game(tmp_path, monkeypatch):
    root = tmp_path / "ablations"
    for factor, levels in {"anticipatory": (0.1, 0.5), "hidden": (16, 64)}.items():
        for lv in levels:
            write_runs(root / f"nfsp_{factor}", f"{factor}={lv}", "kuhn_poker", level=float(lv))
    write_runs(root / "nfsp_hidden", "hidden=16", "leduc_poker", level=3.0)   # other game: must be ignored
    write_runs(root / "deep_cfr_traversals", "traversals=25", "kuhn_poker", level=1.0)  # other algo: ignored
    out = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["x", "--algo", "nfsp", "--game", "kuhn_poker",
                                      "--root", str(root), "--out", str(out)])
    make_ablation_figures.main()
    assert sorted(p.name for p in out.iterdir()) == ["ablation_nfsp_kuhn_poker.md",
                                                     "ablation_nfsp_kuhn_poker_iters.png",
                                                     "ablation_nfsp_kuhn_poker_time.png"]
    md = (out / "ablation_nfsp_kuhn_poker.md").read_text(encoding="utf-8")
    assert "### anticipatory" in md and "### hidden" in md and "traversals" not in md
    assert md.count("hidden=16") == 1                            # the Leduc run is not in the Kuhn table


def test_ablation_figures_fail_loudly_on_an_empty_factor_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--algo", "nfsp", "--root", str(tmp_path), "--out", str(tmp_path)])
    (tmp_path / "nfsp_hidden").mkdir()
    with pytest.raises(FileNotFoundError, match="curve.csv"):
        make_ablation_figures.main()


def test_ablation_figures_exit_when_the_game_has_no_ablations(tmp_path, monkeypatch):
    write_runs(tmp_path / "nfsp_hidden", "hidden=16", "kuhn_poker", level=1.0)
    monkeypatch.setattr(sys, "argv", ["x", "--algo", "nfsp", "--game", "leduc_poker",
                                      "--root", str(tmp_path), "--out", str(tmp_path / "figs")])
    with pytest.raises(SystemExit, match="no nfsp ablations for leduc_poker"):
        make_ablation_figures.main()


def test_main_figures_use_readable_names_and_both_axes(tmp_path, monkeypatch):
    write_runs(tmp_path / "runs", "nfsp", "kuhn_poker", level=1.0)
    write_runs(tmp_path / "runs", "os_nfsp", "kuhn_poker", level=2.0)
    out = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "runs"), "--name", "demo", "--out", str(out)])
    make_figures.main()
    assert sorted(p.name for p in out.iterdir()) == ["demo_kuhn_poker_iters.png", "demo_kuhn_poker_time.png"]
    assert set(make_figures.STYLES) <= set(make_figures.NAMES.values())


def test_summary_table_per_game_with_readable_names(tmp_path, monkeypatch):
    from nfsp_deepcfr.experiments import summarize_results
    write_runs(tmp_path / "runs", "nfsp", "kuhn_poker", level=1.0)
    write_runs(tmp_path / "runs", "os_cfr", "kuhn_poker", level=0.5, seeds=(0,))
    write_runs(tmp_path / "runs", "nfsp", "leduc_poker", level=2.0)
    out = tmp_path / "summary.md"
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "runs"), "--out", str(out)])
    summarize_results.main()
    md = out.read_text(encoding="utf-8")
    assert md.index("### kuhn_poker") < md.index("### leduc_poker")
    assert "| NFSP (ours) | 100 | 0.0105 | 0.0007 | 0.0105 | 2 | 2 |" in md
    assert "| CFR (OpenSpiel C++) | 100 | 0.0050 | - | 0.0050 | 1 | 1 |" in md   # single seed: no sd
