"""Exposes the NFSP average-policy networks through the shared policy interface."""

import numpy as np
import torch

from nfsp_deepcfr.networks import masked_softmax


class NetworkPolicy:
    """Per-player policy networks -> `action_probabilities` / `batch_action_probabilities`.

    Used for NFSP average policies and the Deep CFR strategy network alike.
    """

    def __init__(self, nets: list[torch.nn.Module], num_actions: int):
        self.nets, self.num_actions = nets, num_actions

    @torch.no_grad()
    def batch_action_probabilities(self, states) -> np.ndarray:
        out = np.zeros((len(states), self.num_actions))
        players = np.array([s.current_player() for s in states])
        for p, net in enumerate(self.nets):
            idx = np.flatnonzero(players == p)
            if len(idx) == 0:
                continue
            obs = torch.tensor(np.array([states[i].information_state_tensor() for i in idx]), dtype=torch.float32)
            mask = torch.zeros(len(idx), self.num_actions)
            for row, i in enumerate(idx):
                mask[row, states[i].legal_actions()] = 1.0
            out[idx] = masked_softmax(net(obs), mask).numpy()
        return out

    def action_probabilities(self, state) -> dict[int, float]:
        probs = self.batch_action_probabilities([state])[0]
        return {a: float(probs[a]) for a in state.legal_actions()}
