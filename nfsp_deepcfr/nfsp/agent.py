"""NFSP agent (Heinrich & Silver, 2016) for one player.

Two networks:
  Q  (best response): DQN on a circular replay buffer, target network, epsilon-greedy.
  Pi (average policy): supervised classification on a reservoir buffer of the
                       agent's own best-response actions.
Each episode the agent plays its best response with probability eta
(anticipatory parameter), otherwise its average policy. The average policy is
what converges toward equilibrium and what gets evaluated.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from nfsp_deepcfr.buffers import ReplayBuffer, ReservoirBuffer
from nfsp_deepcfr.networks import MLP, NEG, masked_logits, masked_softmax


@dataclass
class NFSPConfig:
    hidden: list[int] = field(default_factory=lambda: [64])
    replay_capacity: int = 200_000
    reservoir_capacity: int = 2_000_000
    anticipatory: float = 0.1
    batch_size: int = 128
    learn_every: int = 64            # agent steps between learning updates
    min_buffer_to_learn: int = 1_000
    rl_lr: float = 0.01
    sl_lr: float = 0.01
    optimizer: str = "sgd"           # "sgd" (as in the paper) or "adam"
    target_update_every: int = 300   # learning updates between target syncs
    eps_start: float = 0.06
    eps_end: float = 0.0
    eps_decay_steps: int = 1_000_000  # agent steps
    huber: bool = True


def _optim(name, params, lr):
    return {"sgd": torch.optim.SGD, "adam": torch.optim.Adam}[name](params, lr=lr)


class NFSPAgent:
    def __init__(self, obs_dim: int, num_actions: int, cfg: NFSPConfig, rng: np.random.Generator):
        self.cfg, self.rng, self.num_actions = cfg, rng, num_actions
        self.q = MLP(obs_dim, cfg.hidden, num_actions)
        self.q_target = MLP(obs_dim, cfg.hidden, num_actions)
        self.q_target.load_state_dict(self.q.state_dict())
        self.pi = MLP(obs_dim, cfg.hidden, num_actions)
        self.q_opt = _optim(cfg.optimizer, self.q.parameters(), cfg.rl_lr)
        self.pi_opt = _optim(cfg.optimizer, self.pi.parameters(), cfg.sl_lr)
        f32, A = np.float32, num_actions
        self.replay = ReplayBuffer(cfg.replay_capacity, {
            "obs": ((obs_dim,), f32), "action": ((), np.int64), "reward": ((), f32),
            "next_obs": ((obs_dim,), f32), "next_mask": ((A,), f32), "done": ((), f32)})
        self.reservoir = ReservoirBuffer(cfg.reservoir_capacity, {
            "obs": ((obs_dim,), f32), "action": ((), np.int64), "mask": ((A,), f32)}, rng)
        self.steps = 0
        self.learn_steps = 0
        self.best_response_mode = False
        self.last_losses = (float("nan"), float("nan"))

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.steps / max(1, self.cfg.eps_decay_steps))
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def start_episode(self):
        self.best_response_mode = self.rng.random() < self.cfg.anticipatory

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        a = self._choose(obs, mask)
        self.steps += 1
        if self.steps % self.cfg.learn_every == 0:
            self.learn()
        return a

    @torch.no_grad()
    def _choose(self, obs: np.ndarray, mask: np.ndarray) -> int:
        x, m = torch.from_numpy(obs)[None], torch.from_numpy(mask)[None]
        if self.best_response_mode:
            if self.rng.random() < self.epsilon:
                a = int(self.rng.choice(np.flatnonzero(mask)))
            else:
                a = int(masked_logits(self.q(x), m).argmax())
            self.reservoir.add(obs=obs, action=a, mask=mask)
            return a
        p = masked_softmax(self.pi(x), m)[0].numpy().astype(np.float64)
        return int(self.rng.choice(self.num_actions, p=p / p.sum()))  # renormalise float32 rounding

    def add_transition(self, obs, action, reward, next_obs, next_mask, done):
        self.replay.add(obs=obs, action=action, reward=reward, next_obs=next_obs,
                        next_mask=next_mask, done=float(done))

    def learn(self):
        c = self.cfg
        rl_loss = sl_loss = float("nan")
        if len(self.replay) >= max(c.min_buffer_to_learn, c.batch_size):
            rl_loss = self._learn_q()
        if len(self.reservoir) >= max(c.min_buffer_to_learn, c.batch_size):
            sl_loss = self._learn_pi()
        self.last_losses = (rl_loss, sl_loss)

    @torch.no_grad()
    def td_target(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """r + max over the next state's legal actions of Q_target (gamma = 1, episodic)."""
        # Terminal rows have an all-zero next_mask (max is NEG); `done` zeroes the bootstrap below.
        nxt = self.q_target(b["next_obs"]).masked_fill(b["next_mask"] <= 0, NEG).max(1).values
        return b["reward"] + torch.where(b["done"] > 0, torch.zeros_like(nxt), nxt)

    def _learn_q(self) -> float:
        b = {k: torch.from_numpy(v) for k, v in self.replay.sample(self.cfg.batch_size, self.rng).items()}
        q = self.q(b["obs"]).gather(1, b["action"][:, None]).squeeze(1)
        target = self.td_target(b)
        loss = F.smooth_l1_loss(q, target) if self.cfg.huber else F.mse_loss(q, target)
        self.q_opt.zero_grad()
        loss.backward()
        self.q_opt.step()
        self.learn_steps += 1
        if self.learn_steps % self.cfg.target_update_every == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return loss.item()

    def _learn_pi(self) -> float:
        b = {k: torch.from_numpy(v) for k, v in self.reservoir.sample(self.cfg.batch_size, self.rng).items()}
        loss = F.cross_entropy(masked_logits(self.pi(b["obs"]), b["mask"]), b["action"])
        self.pi_opt.zero_grad()
        loss.backward()
        self.pi_opt.step()
        return loss.item()
