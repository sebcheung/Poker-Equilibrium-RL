"""NFSP self-play loop. One "iteration" is one episode (hand) of self-play."""

import numpy as np
import pyspiel
import torch

from eval.exploitability import exploitability
from eval.logger import RunLogger
from nfsp_deepcfr.common import checkpoints, seed_everything
from nfsp_deepcfr.nfsp.agent import NFSPAgent, NFSPConfig
from nfsp_deepcfr.nfsp.policy import NetworkPolicy


def _mask(state, num_actions) -> np.ndarray:
    m = np.zeros(num_actions, dtype=np.float32)
    m[state.legal_actions()] = 1.0
    return m


def play_episode(game, agents: list[NFSPAgent], rng: np.random.Generator):
    """Self-play one hand; each agent stores transitions between its own decisions."""
    A = game.num_distinct_actions()
    state = game.new_initial_state()
    # A transition runs from a player's decision to that same player's next observation: the
    # opponent's move is part of the environment. pending[p] holds (obs, action) until then.
    pending = [None] * len(agents)
    for ag in agents:
        ag.start_episode()
    while not state.is_terminal():
        if state.is_chance_node():
            actions, probs = zip(*state.chance_outcomes())
            state.apply_action(actions[rng.choice(len(actions), p=probs)])
            continue
        p = state.current_player()
        obs = np.asarray(state.information_state_tensor(p), dtype=np.float32)
        mask = _mask(state, A)
        if pending[p] is not None:
            agents[p].add_transition(*pending[p], 0.0, obs, mask, False)
        a = agents[p].act(obs, mask)
        pending[p] = (obs, a)
        state.apply_action(a)
    returns = state.returns()
    for p, ag in enumerate(agents):
        if pending[p] is not None:
            obs = pending[p][0]
            ag.add_transition(*pending[p], returns[p], np.zeros_like(obs), np.zeros(A, np.float32), True)


def average_policy(agents: list[NFSPAgent], num_actions: int) -> NetworkPolicy:
    return NetworkPolicy([ag.pi for ag in agents], num_actions)


def train(game_name: str, cfg: dict, seed: int, out: str, method: str = "nfsp") -> float:
    torch.set_num_threads(1)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    game = pyspiel.load_game(game_name)
    obs_dim, A = game.information_state_tensor_size(), game.num_distinct_actions()
    agent_cfg = NFSPConfig(**cfg.get("agent", {}))
    agents = [NFSPAgent(obs_dim, A, agent_cfg, np.random.default_rng([seed, p])) for p in range(2)]
    episodes = int(cfg["episodes"])
    evals = set(checkpoints(episodes, cfg.get("num_evals", 30)))
    expl = float("nan")
    with RunLogger(out, method, game_name, seed, cfg) as log:
        for ep in range(1, episodes + 1):
            play_episode(game, agents, rng)
            if ep in evals:
                with log.evaluating():
                    expl = exploitability(game, average_policy(agents, A))
                log.log(ep, expl)
        torch.save({f"pi{p}": ag.pi.state_dict() for p, ag in enumerate(agents)}, log.dir / "average_policy.pt")
    return expl
