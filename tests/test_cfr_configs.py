"""The verification and ablation configs: they load, and they differ from the main configs only where they should."""

import itertools
from pathlib import Path

import pyspiel

from cfr.experiments import run_cfr

CONFIGS = Path(run_cfr.__file__).resolve().parents[1] / "configs"
GAMES = ["kuhn", "leduc"]
SWITCHES = {"regret_matching_plus": ("rm", "rmplus"), "alternating_updates": ("sim", "alt"),
            "linear_averaging": ("uniform", "linear")}


def main_config(method, game):
    return run_cfr.load(CONFIGS / f"{method}_{game}.yaml")


def without(cfg, *keys):
    return {key: value for key, value in cfg.items() if key not in keys}


def test_every_config_loads_and_builds_its_solver():
    for path in sorted(CONFIGS.glob("*/*.yaml")):
        cfg = run_cfr.load(path)
        assert path.stem == f"{cfg['method']}_{cfg['game'].removesuffix('_poker')}"
        implementation = "openspiel" if path.parent.name == "verification" else "ours"
        game = pyspiel.load_game(cfg["game"])
        for seed in cfg["seeds"]:
            run_cfr.make_solver(game, cfg["solver"], implementation, seed)


def test_verification_configs_are_the_main_ones_with_smaller_budgets():
    for method, game in itertools.product(["cfr", "cfr_plus", "mccfr_es", "mccfr_os"], GAMES):
        main, short = main_config(method, game), run_cfr.load(CONFIGS / "verification" / f"{method}_{game}.yaml")
        assert short["iterations"] < main["iterations"]
        assert without(short, "iterations") == without(main, "iterations")


def test_the_grid_has_all_eight_settings_named_by_their_switches():
    for game in GAMES:
        settings = set()
        for path in (CONFIGS / "ablations").glob(f"cfr_grid_*_{game}.yaml"):
            cfg = run_cfr.load(path)
            name = "_".join(SWITCHES[key][cfg["solver"][key]] for key in SWITCHES)
            assert cfg["method"] == f"cfr_grid_{name}" and cfg["log_current"] and cfg["seeds"] == [0]
            settings.add(name)
        assert len(settings) == 8


def test_epsilon_sweep_differs_from_the_main_os_config_only_in_epsilon_and_seeds():
    for game in GAMES:
        main = main_config("mccfr_os", game)
        for eps in ("01", "03", "06", "09"):
            cfg = run_cfr.load(CONFIGS / "ablations" / f"mccfr_os_eps{eps}_{game}.yaml")
            assert cfg["solver"]["epsilon"] == int(eps) / 10 and cfg["seeds"] == [0, 1, 2]
            assert without(cfg, "method", "seeds", "solver") == without(main, "method", "seeds", "solver")
            assert without(cfg["solver"], "epsilon") == without(main["solver"], "epsilon")
            if eps == "06":
                assert cfg["solver"] == main["solver"] and set(cfg["seeds"]) <= set(main["seeds"])
