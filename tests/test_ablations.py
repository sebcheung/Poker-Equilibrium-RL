import pandas as pd

from nfsp_deepcfr.experiments.run_ablations import _job, jobs_for


def test_jobs_vary_one_factor_and_keep_the_rest():
    jobs = jobs_for("nfsp", ["anticipatory"], [0, 1, 2], "out", [])
    assert len(jobs) == 4 * 3
    etas = sorted({cfg["agent"]["anticipatory"] for _, cfg, *_ in jobs})
    assert etas == [0.05, 0.1, 0.25, 0.5]
    assert {cfg["agent"]["hidden"][0] for _, cfg, *_ in jobs} == {64}
    assert {out for *_, out, _ in jobs} == {"out/nfsp_anticipatory"}
    assert jobs[0][-1] == "anticipatory=0.05"


def test_labels_have_no_spaces():
    jobs = jobs_for("deep_cfr", ["advantage_hidden"], [0], "out", [])
    assert [j[-1] for j in jobs] == ["advantage_hidden=[16,16]", "advantage_hidden=[64,64]",
                                     "advantage_hidden=[256,256]"]


def test_job_runs_and_labels_csv(tmp_path):
    jobs = jobs_for("deep_cfr", ["traversals"], [0], str(tmp_path),
                    ["iterations=2", "num_evals=2", "solver.advantage_train_steps=5",
                     "solver.strategy_train_steps=5"])
    label, seed, _ = _job(jobs[0])
    df = pd.read_csv(tmp_path / "deep_cfr_traversals" / label / "kuhn_poker" / "seed0" / "curve.csv")
    assert (df.method == "traversals=25").all()
