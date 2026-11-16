"""Deep CFR (Brown et al., 2019) with external-sampling traversals.

Each iteration t, for each traverser p:
  * K external-sampling traversals: at p's nodes every legal action is explored
    and instantaneous regrets are stored in p's advantage reservoir; at the
    opponent's nodes one action is sampled from its current strategy, which is
    stored in the shared strategy reservoir.
  * p's advantage network is retrained from scratch on its reservoir.
Current strategies come from regret matching on predicted advantages.
Samples are weighted by t (linear CFR), so the strategy network trained on the
strategy reservoir approximates the average strategy, which is what is evaluated.
"""

from dataclasses import dataclass, field

import numpy as np
import pyspiel
import torch

from nfsp_deepcfr.buffers import ReservoirBuffer
from nfsp_deepcfr.networks import MLP, masked_softmax


@dataclass
class DeepCFRConfig:
    advantage_hidden: list[int] = field(default_factory=lambda: [64, 64])
    strategy_hidden: list[int] = field(default_factory=lambda: [64, 64])
    traversals: int = 100              # per player per iteration
    advantage_capacity: int = 1_000_000
    strategy_capacity: int = 1_000_000
    advantage_train_steps: int = 200
    strategy_train_steps: int = 2000
    batch_size: int = 256
    lr: float = 1e-3
    layer_norm: bool = False           # LayerNorm before the output layer of both networks


def regret_matching(adv: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Positive-regret normalisation; if no positive regret, play the best predicted action."""
    pos = np.maximum(adv, 0) * mask
    total = pos.sum()
    if total > 0:
        return pos / total
    out = np.zeros_like(adv)
    out[np.where(mask > 0, adv, -np.inf).argmax()] = 1.0
    return out


def weighted_mse(pred, target, mask, weight) -> torch.Tensor:
    """Mean over samples of t-weighted squared error over legal actions (weights normalised to mean 1)."""
    w = weight / weight.mean()
    return (w[:, None] * mask * (pred - target) ** 2).sum(1).mean()


class DeepCFRSolver:
    def __init__(self, game: pyspiel.Game, cfg: DeepCFRConfig, rng: np.random.Generator):
        self.game, self.cfg, self.rng = game, cfg, rng
        self.obs_dim, self.A = game.information_state_tensor_size(), game.num_distinct_actions()
        f32 = np.float32
        fields = {"obs": ((self.obs_dim,), f32), "target": ((self.A,), f32),
                  "mask": ((self.A,), f32), "t": ((), f32)}
        self.adv_mem = [ReservoirBuffer(cfg.advantage_capacity, fields, rng) for _ in range(2)]
        self.strat_mem = ReservoirBuffer(cfg.strategy_capacity, fields, rng)
        self.adv_nets: list[MLP | None] = [None, None]  # None -> uniform before first training
        self.strategy_net = MLP(self.obs_dim, cfg.strategy_hidden, self.A, cfg.layer_norm)
        self.iteration = 0
        self._cache: list[dict] = [{}, {}]

    # Strategy of player p at a state, from its current advantage network.
    # Memoised per iteration: the network is fixed while traversing.
    def _strategy(self, state, p):
        key = state.information_state_string(p)
        hit = self._cache[p].get(key)
        if hit is not None:
            return hit
        obs = np.asarray(state.information_state_tensor(p), dtype=np.float32)
        mask = np.zeros(self.A, dtype=np.float32)
        mask[state.legal_actions()] = 1.0
        if self.adv_nets[p] is None:
            sigma = mask / mask.sum()
        else:
            with torch.no_grad():
                adv = self.adv_nets[p](torch.from_numpy(obs)[None])[0].numpy()
            sigma = regret_matching(adv, mask)
        self._cache[p][key] = (obs, mask, sigma)
        return obs, mask, sigma

    def traverse(self, state, p: int) -> float:
        if state.is_terminal():
            return state.returns()[p]
        if state.is_chance_node():
            actions, probs = zip(*state.chance_outcomes())
            return self.traverse(state.child(actions[self.rng.choice(len(actions), p=probs)]), p)
        cur = state.current_player()
        obs, mask, sigma = self._strategy(state, cur)
        t = float(self.iteration)
        if cur == p:
            values = np.zeros(self.A, dtype=np.float32)
            for a in state.legal_actions():
                values[a] = self.traverse(state.child(a), p)
            ev = float(sigma @ values)
            # Instantaneous regret of this visit. The net regresses these (t-weighted), so its output
            # approximates cumulative regret, and regret matching on it gives the current strategy.
            self.adv_mem[p].add(obs=obs, target=(values - ev) * mask, mask=mask, t=t)
            return ev
        # The opponent's strategy here; later iterations weigh more (Linear CFR), so the strategy
        # net fitted to these samples approximates the average strategy.
        self.strat_mem.add(obs=obs, target=sigma, mask=mask, t=t)
        return self.traverse(state.child(int(self.rng.choice(self.A, p=sigma))), p)

    def _fit(self, net, mem, steps, loss_fn):
        opt = torch.optim.Adam(net.parameters(), lr=self.cfg.lr)
        for _ in range(steps):
            b = {k: torch.from_numpy(v) for k, v in mem.sample(self.cfg.batch_size, self.rng).items()}
            loss = loss_fn(net, b)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return loss.item()

    def iterate(self):
        """One Deep CFR iteration (t starts at 1)."""
        self.iteration += 1
        root = self.game.new_initial_state()
        for p in range(2):
            self._cache = [{}, {}]
            for _ in range(self.cfg.traversals):
                self.traverse(root.clone(), p)
            net = MLP(self.obs_dim, self.cfg.advantage_hidden, self.A, self.cfg.layer_norm)  # retrain from scratch
            self._fit(net, self.adv_mem[p], self.cfg.advantage_train_steps,
                      lambda n, b: weighted_mse(n(b["obs"]), b["target"], b["mask"], b["t"]))
            self.adv_nets[p] = net

    def train_strategy_network(self) -> float:
        """Fits the average strategy from scratch on the strategy reservoir."""
        self.strategy_net = MLP(self.obs_dim, self.cfg.strategy_hidden, self.A, self.cfg.layer_norm)
        if len(self.strat_mem) == 0:
            return float("nan")
        return self._fit(self.strategy_net, self.strat_mem, self.cfg.strategy_train_steps,
                         lambda n, b: weighted_mse(masked_softmax(n(b["obs"]), b["mask"]),
                                                   b["target"], b["mask"], b["t"]))
