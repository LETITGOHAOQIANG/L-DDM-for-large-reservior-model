"""
Overlapping additive Schwarz iteration with a (learned) local solver.

    SchwarzSolver(perm, poro, cf_map, P, overlap, pad, device)
        .step(local, p_prev, bhp_map, well_map, ...) -> p, info

One report step:
  1. first guess of p(t) (warm start from p(t-1));
  2. every subdomain takes p(t) of the current global field on its outer ring as Dirichlet
     data and is solved by `local` (batched);
  3. the global field is the partition-of-unity sum of the subdomain solutions;
  4. subdomains whose ring values changed by more than tol (RMS) since their last solve
     are solved again; stop when there are none.

Closed outer boundary: the cells outside the reservoir are the mirror image of the cells
inside (k, phi, wells and p). For cell-centred TPFA this is exactly the no-flow condition,
and the boundary cells become ordinary interior cells of a subdomain (otherwise nobody
would update them, because the ring of a subdomain is given, not solved).

local(perm, poro, p_prev, p_ring, bhp, well, cf, ids) -> p(t), (B, P, P); all inputs
(B, P, P) except p_ring (B, n_ring); ids = subdomain indices.
"""

from __future__ import annotations

import numpy as np
import torch

from src.local.data import ring_mask


def layout_1d(n, P, overlap, pad):
    """Mirror padding and subdomain origins along one axis: (left pad, extended size, origins)."""
    s = P - overlap
    m = max(1, int(np.ceil((n + 2 * pad - P) / s)) + 1)
    n_ext = P + (m - 1) * s
    left = (n_ext - n) // 2
    if n_ext - n - left > n:
        raise ValueError(f"model side {n} too small for P = {P}, pad = {pad}")
    return left, n_ext, s * np.arange(m)


def mirror_index(n, left, n_ext):
    """Index of the real cell behind every extended cell (cell -1 is the image of cell 0)."""
    i = np.arange(n_ext) - left
    i = np.where(i < 0, -i - 1, i)
    return np.where(i >= n, 2 * n - 1 - i, i)


def pou_1d(n_ext, origins, P, overlap):
    """(m, P) weights along one axis: linear ramp over the overlap, 0 on the ring, sum = 1."""
    ramp = np.minimum(np.arange(P), np.arange(P)[::-1]).astype(float)
    ramp = np.minimum(ramp / max(overlap - 1, 1), 1.0)
    w = np.repeat(ramp[None], len(origins), 0)
    tot = np.zeros(n_ext)
    for k, o in enumerate(origins):
        tot[o:o + P] += w[k]
    tot[tot == 0] = 1.0                                   # outermost cells of the padding only
    return np.stack([w[k] / tot[o:o + P] for k, o in enumerate(origins)])


class SchwarzSolver:
    def __init__(self, perm, poro, cf_map, P=80, overlap=20, pad=10, device="cpu"):
        if not 2 <= overlap <= P // 2:
            raise ValueError("overlap must be between 2 and P / 2")
        if pad < 1:
            raise ValueError("pad must be >= 1")
        self.nx, self.ny = perm.shape
        self.P, self.dev = P, torch.device(device)
        lx, self.ex, ox = layout_1d(self.nx, P, overlap, pad)
        ly, self.ey, oy = layout_1d(self.ny, P, overlap, pad)
        self.lx, self.ly = lx, ly
        t = lambda a: torch.as_tensor(a, dtype=torch.long, device=self.dev)  # noqa: E731
        self.mi, self.mj = t(mirror_index(self.nx, lx, self.ex)), t(mirror_index(self.ny, ly, self.ey))
        self.m = (len(ox), len(oy))
        self.n = len(ox) * len(oy)
        OX, OY = np.meshgrid(ox, oy, indexing="ij")
        self.origin = t(OX.ravel() * self.ey + OY.ravel())
        self.gx, self.gy = [t(a.ravel()) for a in np.meshgrid(np.arange(len(ox)), np.arange(len(oy)), indexing="ij")]
        self.local_idx = t((np.arange(P)[:, None] * self.ey + np.arange(P)[None]).ravel())
        ri, rj = np.where(ring_mask(P))
        self.ring_idx = t(ri * self.ey + rj)
        f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.dev)  # noqa: E731
        self.wx, self.wy = f(pou_1d(self.ex, ox, P, overlap)), f(pou_1d(self.ey, oy, P, overlap))
        self.perm, self.poro, self.cf = (self.extend(f(a)).reshape(-1) for a in (perm, poro, cf_map))

    def extend(self, F):
        """(nx, ny) -> mirrored (ex, ey)."""
        return F[self.mi][:, self.mj]

    def crop(self, F):
        return F.view(self.ex, self.ey)[self.lx:self.lx + self.nx, self.ly:self.ly + self.ny]

    def _patch(self, F, ids):
        return F[self.origin[ids, None] + self.local_idx].view(-1, self.P, self.P)

    def _ring(self, F, ids):
        return F[self.origin[ids, None] + self.ring_idx]

    @torch.no_grad()
    def step(self, local, p_prev, bhp_map, well_map, p_init=None, tol=0.02, max_iter=30, batch=512):
        """p_prev, bhp_map, well_map, p_init: (nx, ny) tensors on the device. Returns p(t), info."""
        pp = self.extend(p_prev).reshape(-1)
        bh, wl = self.extend(bhp_map).reshape(-1), self.extend(well_map).reshape(-1)
        p = pp.clone() if p_init is None else self.extend(p_init).reshape(-1).clone()
        all_ids = torch.arange(self.n, device=self.dev)
        ring_used = torch.empty(self.n, len(self.ring_idx), device=self.dev)
        U = torch.empty(self.n, self.P, self.P, device=self.dev)      # last solution of every subdomain
        active, solves, hist = all_ids, 0, []
        for it in range(1, max_iter + 1):
            first = it == 1
            acc = torch.zeros_like(p) if first else p.clone()
            for ids in active.split(batch):
                r = self._ring(p, ids)
                u = local(self._patch(self.perm, ids), self._patch(self.poro, ids), self._patch(pp, ids), r,
                          self._patch(bh, ids), self._patch(wl, ids), self._patch(self.cf, ids), ids).float()
                d = u if first else u - U[ids]
                w = self.wx[self.gx[ids]][:, :, None] * self.wy[self.gy[ids]][:, None, :]
                acc.index_add_(0, (self.origin[ids, None] + self.local_idx).reshape(-1), (w * d).reshape(-1))
                U[ids], ring_used[ids] = u, r
            solves += len(active)
            p = self.extend(self.crop(acc)).reshape(-1)               # refresh the mirrored cells
            ch = torch.cat([((self._ring(p, i) - ring_used[i]) ** 2).mean(1).sqrt() for i in all_ids.split(8192)])
            hist.append(float(ch.max()))
            active = all_ids[ch > tol]
            if len(active) == 0:
                break
        return self.crop(p).clone(), {"iterations": it, "solves": solves, "sweeps": solves / self.n,
                                      "ring_change": hist, "converged": len(active) == 0}
