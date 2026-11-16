"""Experiment plumbing shared by all runners: seeding, configs, eval schedules."""

import copy
import random
from pathlib import Path

import numpy as np
import yaml


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def checkpoints(total: int, num: int = 30) -> list[int]:
    """Log-spaced, deduplicated iteration numbers in [1, total], always including total."""
    pts = np.unique(np.geomspace(1, total, num).round().astype(int))
    return [int(p) for p in pts]


def _parse(value: str):
    return yaml.safe_load(value)


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Loads YAML and applies `a.b=value` overrides (values parsed as YAML)."""
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = _parse(value)
    return cfg
