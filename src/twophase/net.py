"""
Two-phase local solver: the U-Net of the single-phase study with two outputs.

    TwoPhaseSolver(cfg_model)(x, ext, ring) -> (B, 2, P, P): dp / dp_std, dSw / ds_std
interior: dp = extension of the ring + net,  dSw = net alone (an extended ring would smear the front);
ring: the given boundary values of both.
"""

from __future__ import annotations

import torch

from src.local.model import LocalSolver
from src.twophase.data import C_IN


class TwoPhaseSolver(LocalSolver):
    def __init__(self, cfg):
        super().__init__(cfg, C_IN, 2)

    def forward(self, x, ext, ring):
        o = self.net(x) * (1.0 - ring)
        return torch.stack([ext[:, 0] + o[:, 0], ext[:, 1] * ring + o[:, 1]], 1)
