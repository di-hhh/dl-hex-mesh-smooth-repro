"""Shared PointNet-style blocks. No neighborhood selection, padding or losses here."""

import itertools

import torch
from torch import nn


def dense(n_in, n_out):
    layer = nn.Linear(n_in, n_out)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def hidden_stack(widths, eps):
    layers = []
    for a, b in itertools.pairwise(widths):
        layers.extend([dense(a, b), nn.LayerNorm(b, eps=eps), nn.ReLU()])
    return nn.Sequential(*layers)


class PointEncoder(nn.Module):
    """One MLP shared by all rows. LayerNorm reduces only the last axis."""

    def __init__(self, widths, eps):
        super().__init__()
        self.shared = hidden_stack([3, *widths], eps)

    def forward(self, points):
        return self.shared(points)


class MaxPool(nn.Module):
    """No mask: padded zero rows participate in feature extraction and pooling."""

    def forward(self, features):
        return torch.amax(features, dim=1)


class DisplacementHead(nn.Module):
    def __init__(self, dim, hidden, eps):
        super().__init__()
        self.hidden = hidden_stack([dim, *hidden], eps)
        self.output = dense(hidden[-1], 3)

    def forward(self, pooled):
        return self.output(self.hidden(pooled))
