"""Run logger: CSV schema, metadata, eval-time exclusion."""

import json
import time

import pandas as pd

from eval.logger import CSV_COLUMNS, RunLogger, config_hash


def test_writes_csv_and_meta(tmp_path):
    cfg = {"lr": 0.1, "hidden": [64]}
    with RunLogger(tmp_path, "nfsp", "kuhn_poker", 3, cfg) as log:
        log.log(0, 0.5)
        log.log(10, 0.25, wallclock_s=1.5)
    run = tmp_path / "nfsp" / "kuhn_poker" / "seed3"
    df = pd.read_csv(run / "curve.csv")
    assert list(df.columns) == CSV_COLUMNS
    assert df.iteration.tolist() == [0, 10] and df.wallclock_s.iloc[1] == 1.5
    meta = json.loads((run / "meta.json").read_text())
    assert meta["seed"] == 3 and meta["config"] == cfg and meta["config_hash"] == df.config_hash[0]
    assert len(meta["git"]["commit"]) == 40


def test_dirty_flag_ignores_only_untracked_results(tmp_path, monkeypatch):
    import subprocess
    from eval import logger
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo,
                                    check=True, capture_output=True)
    git("init")
    (repo / "code.py").write_text("x = 1\n")
    git("add", "code.py")
    git("commit", "-m", "init")
    monkeypatch.setattr(logger, "REPO_ROOT", repo)
    (repo / "results").mkdir()
    (repo / "results" / "curve.csv").write_text("untracked\n")
    assert logger.git_commit()["dirty"] is False
    (repo / "new_module.py").write_text("y = 1\n")  # untracked source file
    assert logger.git_commit()["dirty"] is True
    (repo / "new_module.py").unlink()
    (repo / "code.py").write_text("x = 2\n")
    assert logger.git_commit()["dirty"] is True


def test_excludes_eval_time(tmp_path):
    with RunLogger(tmp_path, "m", "g", 0, {}) as log:
        with log.evaluating():
            time.sleep(0.2)
        assert log.elapsed < 0.1


def test_config_hash_is_order_independent():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1}) != config_hash({"a": 2, "b": 2})
