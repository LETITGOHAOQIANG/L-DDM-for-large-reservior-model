"""
Local solver network: U-Net with residual blocks and GroupNorm (PPNO-like: lifting,
down / up levels with skip connections, middle block, projection).

    LocalSolver(cfg_model, c_in=8)(x, ext, ring) -> dp_hat / dp_std, (B, P, P)
dp_hat = ext + net(x) in the interior; on the ring dp_hat = ext (the given boundary data).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, groups):
        super().__init__()
        self.n1 = nn.GroupNorm(min(groups, c_in), c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.n2 = nn.GroupNorm(min(groups, c_out), c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.c1(F.gelu(self.n1(x)))
        h = self.c2(F.gelu(self.n2(h)))
        return h + self.skip(x)


class LocalSolver(nn.Module):
    def __init__(self, cfg, c_in=8, c_out=1):
        super().__init__()
        w, nb, g = list(cfg["widths"]), int(cfg["blocks"]), int(cfg["groups"])
        self.lift = nn.Conv2d(c_in, w[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.pool = nn.ModuleList()
        c = w[0]
        for k, ck in enumerate(w):
            self.down.append(nn.Sequential(*[ResBlock(c if b == 0 else ck, ck, g) for b in range(nb)]))
            c = ck
            if k < len(w) - 1:
                self.pool.append(nn.Conv2d(ck, ck, 3, stride=2, padding=1))
        self.mid = nn.Sequential(ResBlock(c, c, g), ResBlock(c, c, g))
        self.up = nn.ModuleList()
        self.upconv = nn.ModuleList()
        for k in range(len(w) - 2, -1, -1):
            self.upconv.append(nn.ConvTranspose2d(c, w[k], 2, stride=2))
            self.up.append(nn.Sequential(*[ResBlock(2 * w[k] if b == 0 else w[k], w[k], g) for b in range(nb)]))
            c = w[k]
        self.proj = nn.Sequential(nn.GroupNorm(min(g, c), c), nn.GELU(), nn.Conv2d(c, c_out, 1))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def net(self, x):
        h = self.lift(x)
        skips = []
        for k, blk in enumerate(self.down):
            h = blk(h)
            if k < len(self.pool):
                skips.append(h)
                h = self.pool[k](h)
        h = self.mid(h)
        for up, blk in zip(self.upconv, self.up):
            h = up(h)
            s = skips.pop()
            if h.shape[-2:] != s.shape[-2:]:
                h = F.interpolate(h, size=s.shape[-2:], mode="nearest")
            h = blk(torch.cat([h, s], 1))
        return self.proj(h).float()

    def forward(self, x, ext, ring):
        return ext + self.net(x)[:, 0] * (1.0 - ring)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
