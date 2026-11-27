"""CFR figures and tables: runs with their node counts, matched-cost lookups, switch effects and reproducibility."""

import csv
import sys
from itertools import product

import numpy as np
import pandas as pd
import pytest

from cfr.experiments import make_ablation_figures, make_figures, summarize_results
from eval.logger import RunLogger


def write_run(root, method, game, seed, values, nodes_per_iter=10.0, seconds_per_iter=0.01, current=None,
              finished=True):
    """A run with exploitability `values[it]` at each checkpoint `it`, and its extra.csv."""
    with RunLogger(root, method, game, seed, {"method": method}) as log:
        for it, value in values.items():
            log.log(it, value, wallclock_s=seconds_per_iter * it)
    folder = root / method / game / f"seed{seed}"
    with open(folder / "extra.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["iteration", "nodes_touched", "current_exploitability"])
        for it in values:
            out.writerow([it, nodes_per_iter * it, "" if current is None else current])
    if finished:
        (folder / "job.json").write_text("{}")


def power_law(level, its=(1, 10, 100, 1000)):
    return {it: level / it for it in its}


def test_finished_runs_are_joined_with_their_node_counts(tmp_path):
    write_run(tmp_path, "cfr", "kuhn_poker", 0, power_law(1.0), nodes_per_iter=58)
    write_run(tmp_path, "cfr", "kuhn_poker", 1, power_law(1.0), finished=False)
    df = make_figures.load_cfr_runs(tmp_path)
    assert list(df.nodes_touched) == [58, 580, 5800, 58000]
    assert df.current_exploitability.isna().all()


def test_lookups_interpolate_in_log_log_space():
    run = pd.DataFrame({"iteration": [1, 10, 100, 1000], "exploitability": [1, 0.1, 0.01, 0.001]})
    assert summarize_results.at(run, "iteration", 30) == pytest.approx(1 / 30)
    assert np.isnan(summarize_results.at(run, "iteration", 2000))
    agg = run.rename(columns={"exploitability": "gmean"})
    assert summarize_results.reach(agg, "iteration", 0.003) == pytest.approx(1000 / 3)
    assert summarize_results.reach(agg, "iteration", 2.0) == 1
    assert np.isnan(summarize_results.reach(agg, "iteration", 1e-4))


def test_spread_is_the_geometric_mean_and_the_sd_of_log10():
    assert summarize_results.spread([0.1, 0.001]) == f"0.01 ({np.std([-1, -3], ddof=1):.2f})"
    assert summarize_results.spread([0.5]) == "0.5"
    assert summarize_results.spread([0.1, np.nan]) == "-"  # a seed that didn't get that far


def test_our_runs_are_cut_at_the_first_checkpoint_past_where_openspiel_stopped():
    ours = pd.DataFrame({"method": ["cfr"] * 3 + ["mccfr_es"], "game": "kuhn_poker", "iteration": [1, 10, 100, 1]})
    for last, kept in [(10, [1, 10]), (50, [1, 10, 100]), (500, [1, 10, 100])]:
        reference = pd.DataFrame({"method": "os_py_cfr", "game": "kuhn_poker", "iteration": [1, last]})
        assert list(make_figures.clip_to(ours, reference).iteration) == kept


def test_summary_tables_cover_every_method_and_axis(tmp_path):
    write_run(tmp_path, "cfr_plus", "kuhn_poker", 0, power_law(1.0))
    for seed in (0, 1):
        write_run(tmp_path, "mccfr_os", "kuhn_poker", seed, power_law(10.0 * (seed + 1)))
    write_run(tmp_path, "cfr", "kuhn_poker", 0, power_law(1.5))
    write_run(tmp_path, "nfsp", "kuhn_poker", 0, power_law(1.0))
    text = summarize_results.tables(make_figures.load_cfr_runs(tmp_path))
    sd = np.std(np.log10([0.01, 0.02]), ddof=1)
    assert "| CFR+ (ours) | 1 | 1,000 | 10 | 10 | 10 | 0.001 |" in text
    assert f"| OS-MCCFR (ours) | 2 | 1,000 | 10 | 10 | 10 | 0.0141 ({sd:.2f}) |" in text
    assert text.count("to reach a target") == 3 and text.count("Exploitability at matched") == 2
    assert "| method | 0.1 s | 1 s | 10 s |" in text  # decades up to the shortest run, and its length
    assert "| CFR (ours) | 15 | 150 | - |" in text  # iterations to reach 0.1, 0.01 and never 0.001
    assert "nfsp" not in text.lower()


def test_figures_for_main_runs_neural_runs_and_verification(tmp_path, monkeypatch):
    main, neural, verification, out = (tmp_path / name for name in ("main", "neural", "verification", "figs"))
    write_run(main, "cfr", "kuhn_poker", 0, power_law(1.0))
    write_run(verification, "os_py_cfr", "kuhn_poker", 0, power_law(1.0, its=(1, 10)))
    with RunLogger(neural, "nfsp", "kuhn_poker", 0, {}) as log:
        log.log(1, 1.0, wallclock_s=1.0)
        log.log(10, 0.5, wallclock_s=10.0)
    monkeypatch.setattr(sys, "argv", ["x", "--main", str(main), "--neural", str(neural),
                                      "--verification", str(verification), "--out", str(out)])
    make_figures.main()
    assert sorted(p.name for p in out.iterdir()) == [
        "all_kuhn_poker_iters.png", "all_kuhn_poker_time.png", "cfr_kuhn_poker_iters.png",
        "cfr_kuhn_poker_nodes.png", "cfr_kuhn_poker_time.png", "verification_kuhn_poker_iters.png"]


def test_switch_effects_are_recovered_from_the_grid(tmp_path):
    factor = {"rmplus": 0.5, "alt": 0.8, "linear": 0.9}
    for rm, updates, averaging in product(["rm", "rmplus"], ["sim", "alt"], ["uniform", "linear"]):
        level = np.prod([factor.get(part, 1.0) for part in (rm, updates, averaging)])
        write_run(tmp_path, f"cfr_grid_{rm}_{updates}_{averaging}", "kuhn_poker", 0, power_law(level),
                  nodes_per_iter=20.0 if updates == "alt" else 10.0, current=0.5)
    runs = make_figures.load_cfr_runs(tmp_path)
    lines = make_ablation_figures.grid_table(runs)
    # Alternating runs touch twice the nodes per iteration, so at matched nodes they are half as far along.
    assert "- RM+: 0.5; alt linear 0.5; alt uniform 0.5; sim linear 0.5; sim uniform 0.5" in lines
    assert "- linear averaging: 0.9; RM alt 0.9; RM sim 0.9; RM+ alt 0.9; RM+ sim 0.9" in lines
    assert any(line.startswith("- alternating: 1.6; ") for line in lines)
    assert any(line.startswith("| RM+, alt, linear (CFR+) | 1,000 |") for line in lines)
    lines = make_ablation_figures.grid_table(runs[runs.method != "cfr_grid_rm_sim_uniform"])
    assert "Missing settings: RM, sim, uniform (CFR)." in lines
    assert "- RM+: 0.5 (from 3 of 4 pairs); alt linear 0.5; alt uniform 0.5; sim linear 0.5" in lines


def test_switch_effects_show_an_interaction(tmp_path):
    # Linear averaging helps with RM+ and hurts with RM: the mean effect is 1, the pairs show both.
    for rm, updates, averaging in product(["rm", "rmplus"], ["sim", "alt"], ["uniform", "linear"]):
        level = 1.0 if averaging == "uniform" else (0.1 if rm == "rmplus" else 10.0)
        write_run(tmp_path, f"cfr_grid_{rm}_{updates}_{averaging}", "kuhn_poker", 0, power_law(level), current=0.5)
    lines = make_ablation_figures.grid_table(make_figures.load_cfr_runs(tmp_path))
    assert "- linear averaging: 1; RM alt 10; RM sim 10; RM+ alt 0.1; RM+ sim 0.1" in lines


def test_epsilon_table_checks_the_default_against_the_main_runs(tmp_path):
    main, ablations = tmp_path / "main", tmp_path / "ablations"
    for seed in (0, 1):
        write_run(main, "mccfr_os", "kuhn_poker", seed, power_law(1.0 + seed))
        write_run(ablations, "mccfr_os_eps06", "kuhn_poker", seed, power_law(1.0 + seed))
        write_run(ablations, "mccfr_os_eps01", "kuhn_poker", seed, power_law(3.0))
    runs, main_runs = make_figures.load_cfr_runs(ablations), make_figures.load_cfr_runs(main)
    lines = make_ablation_figures.epsilon_table(runs, main_runs)
    assert lines[-1].endswith("(2 seeds, 8 checkpoints), epsilon 0.6 runs are identical.")
    assert [line.split(" | ")[0] for line in lines if line.startswith("| 0.")] == ["| 0.1", "| 0.6"]
    main_runs.loc[main_runs.iteration == 10, "exploitability"] += 0.25
    assert make_ablation_figures.epsilon_table(runs, main_runs)[-1].endswith(
        "differ by up to 0.25 in exploitability and 0 nodes.")
    assert make_ablation_figures.epsilon_table(runs, None)[-1].endswith("not checked, no main OS-MCCFR runs.")


def test_ablation_figures_and_table_for_both_studies(tmp_path, monkeypatch):
    ablations, out = tmp_path / "ablations", tmp_path / "figs"
    for rm, updates, averaging in product(["rm", "rmplus"], ["sim", "alt"], ["uniform", "linear"]):
        write_run(ablations, f"cfr_grid_{rm}_{updates}_{averaging}", "kuhn_poker", 0, power_law(1.0), current=0.5)
    for seed in (0, 1):
        write_run(ablations, "mccfr_os_eps03", "kuhn_poker", seed, power_law(2.0))
    monkeypatch.setattr(sys, "argv", ["x", "--ablations", str(ablations), "--main", str(tmp_path / "none"),
                                      "--out", str(out), "--table", str(out / "ablations.md")])
    make_ablation_figures.main()
    assert sorted(p.name for p in out.iterdir()) == [
        "ablation_cfr_grid_kuhn_poker_average.png", "ablation_cfr_grid_kuhn_poker_current.png",
        "ablation_os_epsilon_kuhn_poker_iters.png", "ablation_os_epsilon_kuhn_poker_nodes.png", "ablations.md"]
    text = (out / "ablations.md").read_text(encoding="utf-8")
    assert "## CFR+ taken apart: kuhn_poker" in text and "## OS-MCCFR exploration: kuhn_poker" in text
