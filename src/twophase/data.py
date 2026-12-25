"""
Patches and input features of the two-phase local solver.

Raw patch channels (src/twophase/make_patches.py):
    perm, poro, p_prev, p_next, sw_prev, sw_next, bhp, prod_mask, inj_mask, well_cf

Network input (11 channels, all normalised; k in mD, no logarithm):
    0 perm      1 poro      2 p(t-1)      3 Sw(t-1)      (x - mean) / std
    4 ext_dp    boundary extension (1 / d^2) of p(t) - p(t-1) given on the ring, / dp_std
    5 ext_ds    the same for Sw(t) - Sw(t-1), / ds_std  (information only: it is not added to the output)
    6 ring      1 on the Dirichlet ring
    7 producer mask      8 injector mask      (wells flowing in this step)
    9 (p(t-1) - BHP) / drawdown_scale at the wells: > 0 producers, < 0 injectors
   10 CF / std(CF) at the wells
Output (B, 2, P, P): dp / dp_std and dSw / ds_std.
The L-DDM uses the same code; its ring values come from the neighbouring subdomains.
"""

from __future__ import annotations

import numpy as np
import torch

from src.local.data import extension_matrix

RAW = ["perm", "poro", "p_prev", "p_next", "sw_prev", "sw_next", "bhp", "prod_mask", "inj_mask", "well_cf"]
C_IN = 11


class Normaliser2P:
    def __init__(self, stats, cfg, P, device, sw_range):
        """stats: meta["stats"] of the patches (stored in the checkpoint, so that the L-DDM uses the same numbers)."""
        self.stats = stats
        self.s = {k: (float(stats[k]["mean"]), float(stats[k]["std"])) for k in ("perm", "poro", "p_prev", "sw_prev")}
        self.dp_std, self.ds_std = float(stats["dp"]["std"]), float(stats["dsw"]["std"])
        self.cf_std, self.dd_scale = float(stats["well_cf"]["std"]), float(cfg["inputs"]["drawdown_scale"])
        self.lo, self.hi = sw_range
        self.P = P
        W, idx, m = extension_matrix(P, 1, float(cfg["inputs"]["ext_power"]))
        self.W, self.ring_idx, self.ring = W.to(device), idx.to(device), m.to(device).float()
        self.interior = 1.0 - self.ring

    def ring_values(self, F):
        return F.reshape(F.shape[0], -1)[:, self.ring_idx]

    def _ext(self, ring_next, prev, scale):
        return ((ring_next - self.ring_values(prev)) @ self.W.T).view(-1, self.P, self.P) / scale

    def features(self, perm, poro, pp, sp, p_ring, s_ring, bhp, prod, inj, cf):
        """Fields (B, P, P); p_ring, s_ring (B, n_ring) at time t. Returns x (B, 11, P, P), ext (B, 2, P, P)."""
        n = lambda x, k: (x - self.s[k][0]) / self.s[k][1]  # noqa: E731
        ep, es = self._ext(p_ring, pp, self.dp_std), self._ext(s_ring, sp, self.ds_std)
        w = prod + inj
        x = torch.stack([n(perm, "perm"), n(poro, "poro"), n(pp, "p_prev"), n(sp, "sw_prev"), ep, es,
                         self.ring.expand(len(perm), -1, -1), prod, inj, w * (pp - bhp) / self.dd_scale, w * cf / self.cf_std], 1)
        return x, torch.stack([ep, es], 1)

    def physical(self, out, pp, sp):
        """Network output -> p(t), Sw(t) (clipped to the mobile range)."""
        return pp + out[:, 0].float() * self.dp_std, (sp + out[:, 1].float() * self.ds_std).clamp(self.lo, self.hi)


class PatchSet2P:
    """One split, kept on the device."""

    def __init__(self, root, split, device, max_n=None):
        X = np.load(root / f"{split}_fields.npy", mmap_mode="r")
        n = len(X) if max_n is None else min(max_n, len(X))
        self.X, self.n = torch.from_numpy(np.array(X[:n])).to(device), n
        z = np.load(root / f"{split}_index.npz")
        self.index = {k: z[k][:n] for k in z.files}

    def batch(self, ids, augment=False, gen=None):
        b = self.X[ids]
        if augment:
            k = int(torch.randint(0, 4, (1,), generator=gen))
            b = torch.rot90(b, k, dims=(2, 3)) if k else b
            b = torch.flip(b, dims=(2,)) if bool(torch.randint(0, 2, (1,), generator=gen)) else b
        return {nm: b[:, c] for c, nm in enumerate(RAW)}


def make_inputs(norm, r):
    """raw dict -> x, ext, target (B, 2, P, P), well mask."""
    x, ext = norm.features(r["perm"], r["poro"], r["p_prev"], r["sw_prev"], norm.ring_values(r["p_next"]), norm.ring_values(r["sw_next"]),
                           r["bhp"], r["prod_mask"], r["inj_mask"], r["well_cf"])
    y = torch.stack([(r["p_next"] - r["p_prev"]) / norm.dp_std, (r["sw_next"] - r["sw_prev"]) / norm.ds_std], 1)
    return x, ext, y, r["prod_mask"] + r["inj_mask"]
