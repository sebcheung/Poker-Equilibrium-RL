"""MLPs and legal-action masking helpers."""

import torch
from torch import nn

NEG = -1e9  # masked logit: softmax gives illegal actions zero probability


class MLP(nn.Sequential):
    def __init__(self, in_dim: int, hidden: list[int], out_dim: int, layer_norm: bool = False):
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        if layer_norm:  # normalise the last hidden layer, as OpenSpiel's Deep CFR networks do
            layers.append(nn.LayerNorm(d))
        layers.append(nn.Linear(d, out_dim))
        super().__init__(*layers)


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(mask <= 0, NEG)


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.softmax(masked_logits(logits, mask), dim=-1)
