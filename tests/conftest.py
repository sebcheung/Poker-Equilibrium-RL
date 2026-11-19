"""Skips tests marked `slow` unless a marker expression is given, e.g. `pytest -m slow`."""

import pytest


def pytest_collection_modifyitems(config, items):
    if config.getoption("markexpr"):
        return
    skip = pytest.mark.skip(reason="slow; run with -m slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
