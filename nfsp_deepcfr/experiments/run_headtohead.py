"""Head-to-head table between final agents: average chips per hand, seat-swapped.

For each seed s the trained agents from seed s play each other; the table reports
the mean over seeds with a 95% CI across seeds, plus the exact expected value
(computed from the policies, no sampling) as a check on the estimate.

    python -m nfsp_deepcfr.experiments.run_headtohead --game kuhn_poker --seeds 0 1 2 3 4
"""

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd
import pyspiel
import torch

from eval.exploitability import expected_values
from eval.match import mean_ci, play_match
from eval.policy import AlwaysCall, UniformRandom, to_tabular
from nfsp_deepcfr.networks import MLP
from nfsp_deepcfr.nfsp.policy import NetworkPolicy


def load_nfsp(run: Path, game) -> NetworkPolicy:
    cfg = json.loads((run / "meta.json").read_text())["config"]
    hidden = cfg.get("agent", {}).get("hidden", [64])
    state = torch.load(run / "average_policy.pt")
    nets = []
    for p in range(2):
        net = MLP(game.information_state_tensor_size(), hidden, game.num_distinct_actions())
        net.load_state_dict(state[f"pi{p}"])
        nets.append(net)
    return NetworkPolicy(nets, game.num_distinct_actions())


def load_deep_cfr(run: Path, game) -> NetworkPolicy:
    cfg = json.loads((run / "meta.json").read_text())["config"]
    net = MLP(game.information_state_tensor_size(), cfg["solver"]["strategy_hidden"], game.num_distinct_actions(),
              cfg["solver"].get("layer_norm", False))
    net.load_state_dict(torch.load(run / "strategy_net.pt"))
    # One network serves both seats: the info-state tensor encodes which player is acting.
    return NetworkPolicy([net, net], game.num_distinct_actions())


def cfr_reference(game, iterations: int):
    solver = pyspiel.CFRPlusSolver(game)
    for _ in range(iterations):
        solver.evaluate_and_update_policy()
    # The C++ average policy points into the solver's memory; copy it before the solver is freed.
    return to_tabular(game, solver.average_policy())


def seat_averaged_value(game, a, b) -> float:
    return 0.5 * (expected_values(game, a, b)[0] + expected_values(game, b, a)[1])


def build_table(game, agents_per_seed: dict[int, dict], hands: int) -> pd.DataFrame:
    names = list(next(iter(agents_per_seed.values())))
    rows = []
    for a, b in itertools.combinations(names, 2):
        sampled, exact = [], []
        for s, agents in agents_per_seed.items():
            pa, pb = to_tabular(game, agents[a]), to_tabular(game, agents[b])
            sampled.append(play_match(game, pa, pb, hands, seed=s).mean())
            exact.append(seat_averaged_value(game, pa, pb))
        m, ci = mean_ci(sampled)
        rows.append({"agent": a, "opponent": b, "chips_per_hand": m, "ci95": ci,
                     "exact": sum(exact) / len(exact), "seeds": len(sampled), "hands_per_seed": hands})
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    lines = ["| agent | opponent | chips/hand (95% CI over seeds) | exact |", "|---|---|---|---|"]
    for r in df.itertuples():
        lines.append(f"| {r.agent} | {r.opponent} | {r.chips_per_hand:+.4f} ± {r.ci95:.4f} | {r.exact:+.4f} |")
    return "\n".join(lines) + "\n"


def write_table(df: pd.DataFrame, out: Path, game: str):
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{game}.csv", index=False)
    (out / f"{game}.md").write_text(to_markdown(df), encoding="utf-8")  # "±" needs UTF-8 on Windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="kuhn_poker")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--runs", default="results/main")
    ap.add_argument("--hands", type=int, default=50_000)
    ap.add_argument("--cfr-iterations", type=int, default=10_000)
    ap.add_argument("--out", default="results/headtohead")
    args = ap.parse_args()
    game = pyspiel.load_game(args.game)
    cfr = cfr_reference(game, args.cfr_iterations)
    agents = {}
    for s in args.seeds:
        agents[s] = {
            "nfsp": load_nfsp(Path(args.runs) / "nfsp" / args.game / f"seed{s}", game),
            "deep_cfr": load_deep_cfr(Path(args.runs) / "deep_cfr" / args.game / f"seed{s}", game),
            "cfr+_reference": cfr, "random": UniformRandom(), "always_call": AlwaysCall(game),
        }
    df = build_table(game, agents, args.hands)
    write_table(df, Path(args.out), args.game)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
