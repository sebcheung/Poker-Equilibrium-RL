"""Verification only: OpenSpiel's built-in PyTorch NFSP with our config's hyperparameters.

Its curve should land in the same ballpark as ours, not match exactly: the values match, but
OpenSpiel advances its epsilon and target-sync counters only on best-response steps (about
eta of all steps), so those schedules run more slowly than ours.

    python -m nfsp_deepcfr.experiments.run_os_nfsp --config nfsp_deepcfr/configs/nfsp_kuhn.yaml --seeds 0 1 2
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from open_spiel.python import rl_environment
from open_spiel.python.pytorch import nfsp as os_nfsp

from eval.exploitability import exploitability
from eval.logger import RunLogger
from nfsp_deepcfr.common import checkpoints, load_config, seed_everything


class _AveragePolicy:
    def __init__(self, agents, num_actions):
        self.agents, self.num_actions = agents, num_actions

    def action_probabilities(self, state):
        p = state.current_player()
        mask = np.zeros(self.num_actions, dtype=bool)
        mask[state.legal_actions()] = True
        with torch.no_grad():
            _, _, probs = self.agents[p]._act(np.asarray(state.information_state_tensor(p)), mask)
        return {a: float(probs[a]) for a in state.legal_actions()}


def train(cfg: dict, seed: int, out: str) -> float:
    torch.set_num_threads(1)
    seed_everything(seed)
    env = rl_environment.Environment(
        cfg["game"], chance_event_sampler=rl_environment.ChanceEventSampler(seed=seed))
    game = env.game
    obs_dim, A = env.observation_spec()["info_state"][0], env.action_spec()["num_actions"]
    a = cfg["agent"]
    agents = [os_nfsp.NFSP(
        p, obs_dim, A, a["hidden"], a["reservoir_capacity"], a["anticipatory"],
        batch_size=a["batch_size"], rl_learning_rate=a["rl_lr"], sl_learning_rate=a["sl_lr"],
        min_buffer_size_to_learn=a["min_buffer_to_learn"], learn_every=a["learn_every"],
        optimizer_str=a["optimizer"], seed=seed * 10 + p,
        replay_buffer_capacity=a["replay_capacity"],
        update_target_network_every=a["target_update_every"] * a["learn_every"],
        epsilon_start=a["eps_start"], epsilon_end=a["eps_end"],
        epsilon_decay_duration=a["eps_decay_steps"], epsilon_decay_schedule_str="linear",
        loss_str="huber") for p in range(2)]
    episodes = int(cfg["episodes"])
    evals = set(checkpoints(episodes, cfg.get("num_evals", 30)))
    expl = float("nan")
    with RunLogger(out, "os_nfsp", cfg["game"], seed, cfg) as log:
        for ep in range(1, episodes + 1):
            ts = env.reset()
            while not ts.last():
                p = ts.observations["current_player"]
                ts = env.step([agents[p].step(ts).action])
            for ag in agents:
                ag.step(ts)
            if ep in evals:
                with log.evaluating():
                    expl = exploitability(game, _AveragePolicy(agents, A))
                log.log(ep, expl)
    return expl


def _job(args):
    cfg, seed, out = args
    return seed, train(cfg, seed, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="results/verification")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    with ProcessPoolExecutor(len(args.seeds)) as pool:
        for seed, e in pool.map(_job, [(cfg, s, args.out) for s in args.seeds]):
            print(f"{cfg['game']} os_nfsp seed {seed}: final exploitability {e:.4f}")


if __name__ == "__main__":
    main()
