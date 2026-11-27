"""The CFR experiment runner: run files, timing, skipping, failures, both implementations and pinning."""

import itertools
import json
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyspiel
import pytest
import yaml
from open_spiel.python.algorithms import external_sampling_mccfr as os_es
from open_spiel.python.algorithms import outcome_sampling_mccfr as os_os

from cfr.experiments import run_cfr
from cfr.full_tree import CFR_PLUS, CFRSolver
from cfr.mccfr import ExternalSamplingSolver, OutcomeSamplingSolver
from eval.exploitability import exploitability
from eval.logger import CSV_COLUMNS
from eval.plotting import aggregate, load_runs
from eval.policy import to_tabular
from nfsp_deepcfr.common import checkpoints
from nfsp_deepcfr.experiments.summarize_results import to_markdown

KUHN = pyspiel.load_game("kuhn_poker")
CONFIGS = Path(run_cfr.__file__).resolve().parents[1] / "configs"
SWITCHES = ["regret_matching_plus", "alternating_updates", "linear_averaging"]
SOLVERS = {
    "full_tree": {"type": "full_tree", **dict.fromkeys(SWITCHES, True)},
    "external_sampling": {"type": "external_sampling"},
    "outcome_sampling": {"type": "outcome_sampling", "epsilon": 0.6},
}
# Not OpenSpiel's default epsilon of 0.6, so dropping it changes the curve.
OPENSPIEL_MCCFR = {"external_sampling": SOLVERS["external_sampling"],
                   "outcome_sampling": {"type": "outcome_sampling", "epsilon": 0.3}}
PARALLEL = ["--cpus", "0", "1"]
PINNABLE = pytest.mark.skipif(sys.platform != "win32" and not hasattr(os, "sched_setaffinity"),
                              reason="can't pin here")


@pytest.fixture(autouse=True)
def global_rng():
    """OpenSpiel's MCCFR runs seed numpy's global RNG."""
    saved = np.random.get_state()
    yield
    np.random.set_state(saved)


def _config(tmp_path, method, solver, iterations=40, num_evals=10, seeds=(0,), **extra) -> str:
    cfg = {"method": method, "game": "kuhn_poker", "iterations": iterations, "num_evals": num_evals,
           "seeds": list(seeds), "solver": solver, **extra}
    path = tmp_path / f"{method}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def _run(out, *configs, args=()) -> Path:
    run_cfr.main(["--config", *configs, "--out", str(out), *args])
    return Path(out)


def _read(out, method, seed=0):
    folder = Path(out) / method / "kuhn_poker" / f"seed{seed}"
    return (pd.read_csv(folder / "curve.csv"), pd.read_csv(folder / "extra.csv"),
            json.loads((folder / "meta.json").read_text()), json.loads((folder / "job.json").read_text()))


def _files(folder) -> dict:
    return {path.name: path.read_bytes() for path in Path(folder).iterdir()}


def _our_solver(kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "full_tree":
        return CFRSolver(KUHN, CFR_PLUS)
    if kind == "external_sampling":
        return ExternalSamplingSolver(KUHN, rng)
    return OutcomeSamplingSolver(KUHN, rng, 0.6)


def _openspiel_directly(kind, seed, iterations=40, num_evals=10) -> list[float]:
    np.random.seed(seed)
    if kind == "external_sampling":
        solver = os_es.ExternalSamplingSolver(KUHN, average_type=os_es.AverageType.SIMPLE)
    else:
        solver = os_os.OutcomeSamplingSolver(KUHN)
        solver._expl = OPENSPIEL_MCCFR[kind]["epsilon"]
    values, evals = [], set(checkpoints(iterations, num_evals))
    for it in range(1, iterations + 1):
        solver.iteration()
        if it in evals:
            values.append(exploitability(KUHN, solver.average_policy()))
    return values


def _recording(monkeypatch) -> list[float]:
    """Every exploitability the runner computes, at full precision."""
    values = []

    def record(game, policy):
        values.append(exploitability(game, policy))
        return values[-1]

    monkeypatch.setattr(run_cfr, "exploitability", record)
    return values


def test_writes_curve_extra_meta_and_job(tmp_path, capsys):
    out = _run(tmp_path / "out", _config(tmp_path, "cfr_plus", SOLVERS["full_tree"]))
    curve, extra, meta, job = _read(out, "cfr_plus")
    assert list(curve.columns) == CSV_COLUMNS and list(extra.columns) == run_cfr.EXTRA_COLUMNS
    assert curve.iteration.tolist() == extra.iteration.tolist() == checkpoints(40, 10)
    assert set(curve.method) == {"cfr_plus"} and set(curve.game) == {"kuhn_poker"} and set(curve.seed) == {0}
    assert extra.current_exploitability.isna().all()
    assert meta["config"] == {"method": "cfr_plus", "game": "kuhn_poker", "iterations": 40, "num_evals": 10,
                              "solver": SOLVERS["full_tree"], "implementation": "ours"}
    affinity, priority = run_cfr.set_cpu_and_priority(None, False)
    assert job == {"cpu": None, "low_priority": False, "affinity": affinity, "priority": priority,
                   "finished_utc": job["finished_utc"]} and meta["started_utc"] <= job["finished_utc"]
    start, finished, summary = capsys.readouterr().out.splitlines()
    assert start == "start cfr_plus kuhn_poker seed 0" and summary == "1 finished, 0 failed, 0 skipped"
    assert finished.startswith("finished cfr_plus kuhn_poker seed 0: 40 iterations, final exploitability ")


def test_overrides_every_budget_and_seed_list(tmp_path):
    _config(tmp_path, "a", SOLVERS["full_tree"])
    _config(tmp_path, "b", SOLVERS["external_sampling"], iterations=500)
    out = _run(tmp_path / "out", str(tmp_path / "*.yaml"), args=["--iterations", "7", "--seeds", "2", "4"])
    for method, seed in itertools.product(["a", "b"], [2, 4]):
        curve, _, meta, _ = _read(out, method, seed)
        assert curve.iteration.tolist() == checkpoints(7, 10) and meta["config"]["iterations"] == 7
    assert not (out / "a" / "kuhn_poker" / "seed0").exists()


@pytest.mark.parametrize("kind", list(SOLVERS))
def test_logs_what_the_solver_itself_gives(tmp_path, kind):
    out = _run(tmp_path / "out", _config(tmp_path, "m", SOLVERS[kind], seeds=[3], log_current=True))
    curve, extra, _, _ = _read(out, "m", 3)
    solver, evals = _our_solver(kind, 3), set(curve.iteration)
    nodes, average, current = [], [], []
    for it in range(1, 41):
        solver.iterate()
        if it in evals:
            nodes.append(solver.nodes_touched)
            average.append(exploitability(KUHN, solver.average_policy()))
            current.append(exploitability(KUHN, solver.current_policy()))
    assert extra.nodes_touched.tolist() == nodes
    assert curve.exploitability.to_numpy() == pytest.approx(average, rel=1e-7)
    assert extra.current_exploitability.to_numpy() == pytest.approx(current, rel=1e-7)
    assert not np.allclose(average, current)
    saved = run_cfr.load_policy(out / "m" / "kuhn_poker" / "seed3", KUHN).action_probability_array
    assert np.array_equal(saved, to_tabular(KUHN, solver.average_policy()).action_probability_array)


def test_wallclock_counts_only_training(tmp_path, monkeypatch):
    def slow(game, policy):
        time.sleep(0.25)
        return exploitability(game, policy)

    monkeypatch.setattr(run_cfr, "exploitability", slow)
    path = _config(tmp_path, "m", SOLVERS["full_tree"], iterations=10, num_evals=3, log_current=True)
    curve = _read(_run(tmp_path / "out", path), "m")[0]
    assert len(curve) == 3 and np.all(np.diff(curve.wallclock_s) > 0)
    assert curve.wallclock_s.iloc[-1] < 0.25  # one evaluation alone takes 0.25 s


def test_skips_finished_runs_and_reruns_unfinished_ones(tmp_path, capsys):
    path, out = _config(tmp_path, "m", SOLVERS["external_sampling"], seeds=[0, 1]), tmp_path / "out"
    _run(out, path, args=["--seeds", "0"])
    finished = out / "m" / "kuhn_poker" / "seed0"
    before = _files(finished)
    unfinished = finished.parent / "seed1"
    unfinished.mkdir()
    (unfinished / "curve.csv").write_text("left by an interrupted batch")
    capsys.readouterr()
    _run(out, path)
    assert capsys.readouterr().out.startswith(f"skipped m kuhn_poker seed 0: already finished in {finished}\n")
    assert _files(finished) == before
    assert _read(out, "m", 1)[0].iteration.tolist() == checkpoints(40, 10)
    with pytest.raises(ValueError, match="holds a finished run of a different config"):
        _run(out, path, args=["--iterations", "5"])
    assert _files(finished) == before


def test_an_interrupted_batch_leaves_no_unfinished_run(tmp_path, monkeypatch):
    path, out, calls = _config(tmp_path, "m", SOLVERS["full_tree"], seeds=[0, 1]), tmp_path / "out", []

    def interrupt(game, policy):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return exploitability(game, policy)

    monkeypatch.setattr(run_cfr, "exploitability", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _run(out, path)
    assert not (out / "m" / "kuhn_poker" / "seed0").exists()


@pytest.mark.parametrize("cpus", [[], pytest.param(PARALLEL, marks=PINNABLE)], ids=["sequential", "parallel"])
def test_a_failed_job_does_not_stop_the_batch(tmp_path, capsys, cpus):
    # OpenSpiel's MCCFR has no current policy, so logging it fails at the first checkpoint.
    broken = _config(tmp_path, "broken", SOLVERS["outcome_sampling"], log_current=True)
    ok = _config(tmp_path, "ok", SOLVERS["full_tree"], seeds=[0, 1])
    with pytest.raises(SystemExit) as exit:
        _run(tmp_path / "out", broken, ok, args=["--implementation", "openspiel", *cpus])
    assert exit.value.code == 1
    printed = capsys.readouterr()
    assert "os_py_broken kuhn_poker seed 0 failed:\nTraceback" in printed.err and "AttributeError" in printed.err
    assert printed.out.endswith("2 finished, 1 failed, 0 skipped\nfailed: os_py_broken kuhn_poker seed 0\n")
    for seed in (0, 1):
        assert _read(tmp_path / "out", "os_py_ok", seed)[0].iteration.tolist() == checkpoints(40, 10)
    assert not (tmp_path / "out" / "os_py_broken" / "kuhn_poker" / "seed0").exists()


@pytest.mark.parametrize("changes, message", [
    ({"log_curent": True}, "keys must be among"),
    ({"solver": {"type": "full_tree", "regret_matching_plus": True}}, "a full_tree solver takes"),
    ({"solver": {"type": "external_sampling", "epsilon": 0.6}}, "a external_sampling solver takes"),
    ({"solver": {"type": "cfr_br"}}, "a cfr_br solver takes []"),
], ids=["unknown-key", "missing-switch", "extra-parameter", "unknown-type"])
def test_rejects_a_bad_config_before_running_anything(tmp_path, changes, message):
    path = _config(tmp_path, **{"method": "m", "solver": SOLVERS["full_tree"], **changes})
    with pytest.raises(ValueError, match=re.escape(message)):
        _run(tmp_path / "out", path)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("cpus", [["0", "0"], [str(os.cpu_count())]], ids=["twice", "no-such-cpu"])
def test_rejects_bad_cpus(tmp_path, capsys, cpus):
    with pytest.raises(SystemExit):
        _run(tmp_path / "out", _config(tmp_path, "m", SOLVERS["full_tree"]), args=["--cpus", *cpus])
    assert "--cpus must be distinct CPUs" in capsys.readouterr().err


@pytest.mark.parametrize("kind", list(SOLVERS))
def test_runs_openspiel_with_its_own_names(tmp_path, kind):
    path = _config(tmp_path, "m", SOLVERS[kind], iterations=100)
    out = _run(tmp_path / "out", path, args=["--implementation", "openspiel"])
    curve, extra, meta, _ = _read(out, "os_py_m")
    assert curve.iteration.tolist() == checkpoints(100, 10) and set(curve.method) == {"os_py_m"}
    assert extra.nodes_touched.isna().all() and extra.current_exploitability.isna().all()
    assert meta["config"]["implementation"] == "openspiel"
    assert curve.exploitability.iloc[-1] < curve.exploitability.iloc[0]
    saved = run_cfr.load_policy(out / "os_py_m" / "kuhn_poker" / "seed0", KUHN)
    assert exploitability(KUHN, saved) == pytest.approx(curve.exploitability.iloc[-1], rel=1e-7)


def test_default_out_folders(tmp_path, monkeypatch):
    path = _config(tmp_path, "m", SOLVERS["full_tree"], iterations=3)
    monkeypatch.chdir(tmp_path)
    run_cfr.main(["--config", path])
    run_cfr.main(["--config", path, "--implementation", "openspiel"])
    assert (tmp_path / "results/cfr/main/m/kuhn_poker/seed0/job.json").exists()
    assert (tmp_path / "results/cfr/verification/os_py_m/kuhn_poker/seed0/job.json").exists()


@pytest.mark.parametrize("kind", list(OPENSPIEL_MCCFR))
def test_openspiel_mccfr_matches_running_it_directly(tmp_path, monkeypatch, kind):
    values = _recording(monkeypatch)
    _run(tmp_path / "out", _config(tmp_path, "m", OPENSPIEL_MCCFR[kind], seeds=[1, 2]),
         args=["--implementation", "openspiel"])
    first, second = _openspiel_directly(kind, 1), _openspiel_directly(kind, 2)
    assert values == first + second and first != second


@pytest.mark.parametrize("switches", [(True, False, True), (False, True, False)], ids=["rm+-linear", "alternating"])
def test_full_tree_matches_openspiel_at_every_checkpoint(tmp_path, monkeypatch, switches):
    solver = {"type": "full_tree", **dict(zip(SWITCHES, switches))}
    path = _config(tmp_path, "m", solver, iterations=100, num_evals=15, log_current=True)
    values = _recording(monkeypatch)
    _run(tmp_path / "out", path)
    ours = values.copy()
    values.clear()
    _run(tmp_path / "out", path, args=["--implementation", "openspiel"])
    assert len(ours) == len(values) == 2 * len(checkpoints(100, 15))  # average and current at each
    assert np.abs(np.array(ours) - values).max() <= 1e-10


def test_output_reads_with_the_figure_and_summary_tools(tmp_path):
    out = _run(tmp_path / "out", _config(tmp_path, "mccfr_es", SOLVERS["external_sampling"], seeds=[0, 1]),
               _config(tmp_path, "cfr_plus", SOLVERS["full_tree"]))
    df = load_runs(out)
    assert len(df) == 3 * len(checkpoints(40, 10))  # extra.csv isn't read as a curve
    for (method, _), runs in df.groupby(["method", "game"]):
        for x in ("iteration", "wallclock_s"):
            agg = aggregate(runs, x)
            assert len(agg) > 0 and np.isfinite(agg.gmean).all() and agg.n_seeds.iloc[0] == runs.seed.nunique()
    table = to_markdown(df)
    assert "| mccfr_es | 40 |" in table and "| cfr_plus | 40 |" in table


@PINNABLE
@pytest.mark.parametrize("implementation, method, solver", [
    ("ours", "m", SOLVERS["external_sampling"]), ("openspiel", "os_py_m", OPENSPIEL_MCCFR["outcome_sampling"])],
    ids=["ours", "openspiel"])
def test_parallel_run_pins_each_job_and_matches_a_sequential_one(tmp_path, implementation, method, solver):
    path = _config(tmp_path, "m", solver, seeds=[1, 2])
    _run(tmp_path / "parallel", path, args=["--implementation", implementation, *PARALLEL, "--low-priority"])
    _run(tmp_path / "sequential", path, args=["--implementation", implementation])
    low = run_cfr.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else max(os.nice(0), 10)
    curves, cpus, hashes = [], [], set()
    for seed in (1, 2):
        curve, extra, meta, job = _read(tmp_path / "parallel", method, seed)
        expected_curve, expected_extra, expected_meta, _ = _read(tmp_path / "sequential", method, seed)
        assert curve.exploitability.tolist() == expected_curve.exploitability.tolist()
        assert extra.equals(expected_extra)
        assert job["low_priority"] and (job["affinity"], job["priority"]) == ([job["cpu"]], low)  # from the OS
        curves.append(curve.exploitability.tolist())
        cpus.append(job["cpu"])
        hashes |= {meta["config_hash"], expected_meta["config_hash"]}
    assert curves[0] != curves[1] and sorted(cpus) == [0, 1] and len(hashes) == 1


@PINNABLE
def test_ctrl_c_stops_a_parallel_batch(tmp_path, monkeypatch):
    quick = _config(tmp_path, "quick", SOLVERS["external_sampling"])
    slow = _config(tmp_path, "slow", SOLVERS["external_sampling"], iterations=10**9)
    slow_curve, waits = tmp_path / "out" / "slow" / "kuhn_poker" / "seed0" / "curve.csv", []

    def wait(connections):
        waits.append(1)
        if len(waits) == 1:
            return multiprocessing.connection.wait(connections)
        while not slow_curve.exists():  # Ctrl-C while slow is training
            time.sleep(0.05)
        raise KeyboardInterrupt

    monkeypatch.setattr(run_cfr, "wait", wait)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path / "out", quick, slow, args=PARALLEL)
    assert not multiprocessing.active_children()
    assert (tmp_path / "out" / "quick").exists() and not slow_curve.parent.exists()


def test_shipped_configs_load_and_build_their_solvers():
    found = set()
    for path in sorted(CONFIGS.glob("*.yaml")):
        cfg = run_cfr.load(path)
        assert path.stem == f"{cfg['method']}_{cfg['game'].removesuffix('_poker')}"
        assert cfg["num_evals"] == 40
        if cfg["solver"]["type"] == "full_tree":
            assert cfg["seeds"] == [0]  # deterministic
        game = pyspiel.load_game(cfg["game"])
        for implementation in ("ours", "openspiel"):
            run_cfr.make_solver(game, cfg["solver"], implementation, 0)
        found.add((cfg["method"], cfg["game"]))
    assert found >= set(itertools.product(["cfr", "cfr_plus", "mccfr_es", "mccfr_os"], ["kuhn_poker", "leduc_poker"]))
