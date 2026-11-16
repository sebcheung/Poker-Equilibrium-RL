"""Experiment plumbing and the reference runner."""

import pandas as pd
import pytest

from nfsp_deepcfr.common import checkpoints, load_config
from nfsp_deepcfr.experiments import run_reference


def test_checkpoints_are_log_spaced_and_end_at_total():
    pts = checkpoints(10_000, 30)
    assert pts[0] == 1 and pts[-1] == 10_000
    assert pts == sorted(set(pts))
    assert len([p for p in pts if p <= 100]) > len([p for p in pts if p > 1000]) / 2


def test_load_config_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("lr: 0.1\nnet:\n  hidden: [64]\n")
    cfg = load_config(p, ["lr=0.01", "net.hidden=[128, 128]", "new.key=true"])
    assert cfg == {"lr": 0.01, "net": {"hidden": [128, 128]}, "new": {"key": True}}


@pytest.mark.parametrize("method", ["os_cfr", "os_cfr_plus"])
def test_reference_run_converges_on_kuhn(tmp_path, method):
    final = run_reference.run("kuhn_poker", method, 500, str(tmp_path))
    df = pd.read_csv(tmp_path / method / "kuhn_poker" / "seed0" / "curve.csv")
    assert df.iteration.iloc[-1] == 500 and final == pytest.approx(df.exploitability.iloc[-1], rel=1e-6)
    assert final < 0.01 < df.exploitability.iloc[0]
