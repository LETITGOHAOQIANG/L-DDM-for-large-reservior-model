"""
Patch data of the local solver, kept on the GPU, and the input features.

Raw patch channels (src/dataset/make_patches.py):
    logk, poro, p_prev, p_next, bhp, well_mask, well_cf
The stored ln k is converted to k [mD] when a split is loaded (PatchSet); the network never sees ln k.

Network input (8 channels, all normalised):
    0 perm        (k - mean) / std, k in mD
    1 poro        (phi - mean) / std
    2 p_prev      (p(t-1) - mean) / std
    3 ext_dp      boundary extension of dp = p(t) - p(t-1) given on the ring, / dp_std
    4 ring        1 on the Dirichlet ring
    5 well_mask   1 at the open wells
    6 drawdown    (p(t-1) - BHP) / drawdown_scale at the wells, 0 elsewhere
    7 cf          CF / std(CF) at the wells, 0 elsewhere (CF is proportional to k, so no log here either)
Target: dp / dp_std (the whole patch; the loss uses the interior only).

The same feature code is used by the L-DDM: there p(t) on the ring comes from the
neighbouring subdomains of the previous Schwarz iteration.
"""

from __future__ import annotations

import json

import numpy as np
import torch

RAW = ["perm", "poro", "p_prev", "p_next", "bhp", "well_mask", "well_cf"]
C_IN = 8


def ring_mask(P, width=1):
    m = np.zeros((P, P), bool)
    m[:width], m[-width:], m[:, :width], m[:, -width:] = True, True, True, True
    return m


def extension_matrix(P, width=1, power=2.0):
    """(P*P, n_ring) weights: value(x) = sum_k w_k(x) g_k / sum_k w_k(x), w = 1 / d^power.
    Rows of ring cells are the identity (the extension reproduces the ring values)."""
    m = ring_mask(P, width)
    ri, rj = np.where(m)
    gi, gj = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
    d2 = (gi.reshape(-1, 1) - ri[None]) ** 2 + (gj.reshape(-1, 1) - rj[None]) ** 2
    with np.errstate(divide="ignore"):
        w = np.where(d2 > 0, d2.astype(float) ** (-power / 2.0), 0.0)
    on_ring = np.where(m.reshape(-1))[0]
    w[on_ring] = 0.0
    w[on_ring, np.arange(len(ri))] = 1.0
    w /= w.sum(1, keepdims=True)
    flat_idx = ri * P + rj
    return torch.tensor(w, dtype=torch.float32), torch.tensor(flat_idx, dtype=torch.long), torch.tensor(m)


class Normaliser:
    """Statistics of meta.json (training patches) + feature construction, on one device."""

    def __init__(self, meta, cfg, P, device, perm_stats):
        """perm_stats = (mean, std) of k [mD] on the training patches (PatchSet.perm_stats; stored in the checkpoint)."""
        st = meta["stats"]
        self.s = {k: (float(v["mean"]), float(v["std"])) for k, v in st.items()}
        self.s["perm"] = (float(perm_stats[0]), float(perm_stats[1]))
        self.dp_std = float(st["dp"]["std"])
        self.dd_scale = float(cfg["inputs"]["drawdown_scale"])
        self.cf_std = float(st["well_cf"]["std"])
        self.P = P
        W, idx, m = extension_matrix(P, int(cfg["inputs"]["ring"]), float(cfg["inputs"]["ext_power"]))
        self.W, self.ring_idx = W.to(device), idx.to(device)
        self.ring = m.to(device).float()
        self.interior = 1.0 - self.ring

    def state(self):
        return {"s": self.s, "dp_std": self.dp_std, "dd_scale": self.dd_scale,
                "cf_std": self.cf_std}

    def _n(self, x, key):
        m, s = self.s[key]
        return (x - m) / s

    def extend(self, ring_vals):
        """ring_vals (B, n_ring) -> (B, P, P) extension into the patch."""
        return (ring_vals @ self.W.T).view(-1, self.P, self.P)

    def features(self, perm, poro, p_prev, p_ring_next, bhp, well, cf):
        """All (B, P, P) except p_ring_next (B, n_ring): p(t) on the ring cells.
        Returns x (B, 8, P, P) and ext_dp (B, P, P) in units of dp_std."""
        B = perm.shape[0]
        dp_ring = p_ring_next - p_prev.reshape(B, -1)[:, self.ring_idx]
        ext = self.extend(dp_ring) / self.dp_std
        dd = well * (p_prev - bhp) / self.dd_scale
        cfn = well * cf / self.cf_std
        x = torch.stack([self._n(perm, "perm"), self._n(poro, "poro"), self._n(p_prev, "p_prev"), ext,
                         self.ring.expand(B, -1, -1), well, dd, cfn], 1)
        return x, ext

    def ring_values(self, F):
        """(B, P, P) -> (B, n_ring)."""
        return F.reshape(F.shape[0], -1)[:, self.ring_idx]


class PatchSet:
    """One split on the device: raw (n, 7, P, P) float32."""

    def __init__(self, root, split, device, max_n=None):
        X = np.load(root / f"{split}_fields.npy", mmap_mode="r")
        n = len(X) if max_n is None else min(max_n, len(X))
        self.X = torch.from_numpy(np.array(X[:n])).to(device)
        self.X[:, 0] = torch.exp(self.X[:, 0])               # stored ln k -> k [mD]
        idx = np.load(root / f"{split}_index.npz")
        self.index = {k: idx[k][:n] for k in idx.files}
        self.n = n

    def perm_stats(self):
        k = self.X[:, 0].double()
        return float(k.mean()), float(k.std())

    def batch(self, ids, augment=False, gen=None):
        b = self.X[ids]
        if augment:
            k = int(torch.randint(0, 4, (1,), generator=gen))
            if k:
                b = torch.rot90(b, k, dims=(2, 3))
            if bool(torch.randint(0, 2, (1,), generator=gen)):
                b = torch.flip(b, dims=(2,))
        return {nm: b[:, c] for c, nm in enumerate(RAW)}


def load_meta(root):
    return json.loads((root / "meta.json").read_text())


def make_inputs(norm, raw):
    """raw dict of (B, P, P) -> (x, ext, target dp / dp_std, well mask)."""
    p_ring = norm.ring_values(raw["p_next"])
    x, ext = norm.features(raw["perm"], raw["poro"], raw["p_prev"], p_ring, raw["bhp"], raw["well_mask"], raw["well_cf"])
    y = (raw["p_next"] - raw["p_prev"]) / norm.dp_std
    return x, ext, y, raw["well_mask"]
