"""
Overlapping additive Schwarz iteration for (p, Sw) with the two-phase local solver.
Subdomains, partition of unity and mirrored closed boundary are those of the single-phase SchwarzSolver.

    S = Schwarz2P(perm, poro, cf_map, P, overlap, pad, device)
    p, s, info = S.step(local, p_prev, s_prev, bhp, prod, inj, p_init, tol_p, tol_s, max_iter, batch)
    p, s, info = S.resume(local, bhp, prod, inj, changed)      same step, some wells switched (changed: map, 1 there)

S.coarse: optional CoarseCorrection (src/twophase/coarse.py), applied to p after every iteration.

local(perm, poro, pp, sp, p_ring, s_ring, bhp, prod, inj, cf) -> (B, 2, P, P): p(t), Sw(t).
"""

from __future__ import annotations

import torch

from src.ddm.solver import SchwarzSolver


class Schwarz2P(SchwarzSolver):
    coarse = None

    def _maps(self, *F):
        return [self.extend(f).reshape(-1) for f in F]

    @torch.no_grad()
    def step(self, local, p_prev, s_prev, bhp, prod, inj, p_init=None, tol_p=0.1, tol_s=0.002, max_iter=30, batch=512):
        if self.coarse is not None:
            self.coarse.set_wells(bhp, prod, inj)
        self.prev = self._maps(p_prev, s_prev)
        self.G = torch.stack([self.prev[0] if p_init is None else self.extend(p_init).reshape(-1), self.prev[1]])     # current global p, Sw
        nr = len(self.ring_idx)
        self.R, self.U = torch.empty(self.n, 2, nr, device=self.dev), torch.empty(self.n, 2, self.P, self.P, device=self.dev)
        self.par = (tol_p, tol_s, max_iter, batch)
        return self._iterate(local, self._maps(bhp, prod, inj), torch.arange(self.n, device=self.dev), True)

    @torch.no_grad()
    def resume(self, local, bhp, prod, inj, changed):
        if self.coarse is not None:
            self.coarse.set_wells(bhp, prod, inj)
        c = self._maps(changed)[0]
        act = torch.cat([self._patch(c, i).flatten(1).amax(1) > 0 for i in torch.arange(self.n, device=self.dev).split(2048)])
        return self._iterate(local, self._maps(bhp, prod, inj), torch.where(act)[0], False)

    def _iterate(self, local, wells, active, first):
        tol_p, tol_s, max_iter, batch = self.par
        every, solves, hist = torch.arange(self.n, device=self.dev), 0, []
        for it in range(1, max_iter + 1):
            acc = torch.zeros_like(self.G) if first else self.base.clone()      # assembled network solution, without the correction
            for ids in active.split(batch):
                r = torch.stack([self._ring(g, ids) for g in self.G], 1)
                u = local(self._patch(self.perm, ids), self._patch(self.poro, ids), *[self._patch(f, ids) for f in self.prev], r[:, 0], r[:, 1],
                          *[self._patch(f, ids) for f in wells], self._patch(self.cf, ids)).float()
                w = (self.wx[self.gx[ids]][:, :, None] * self.wy[self.gy[ids]][:, None, :])[:, None]
                d = (w * (u if first else u - self.U[ids])).transpose(0, 1).reshape(2, -1)
                acc.index_add_(1, (self.origin[ids, None] + self.local_idx).reshape(-1), d)
                self.U[ids], self.R[ids] = u, r
            first = False
            solves += len(active)
            self.base = acc
            p, s = (self.crop(g) for g in acc)
            if self.coarse is not None:
                p = self.coarse(p, s)
            self.G = torch.stack([self.extend(g).reshape(-1) for g in (p, s)])
            ch = torch.cat([torch.stack([((self._ring(g, i) - self.R[i, k]) ** 2).mean(1).sqrt() for k, g in enumerate(self.G)], 1) for i in every.split(8192)])
            hist.append(ch.amax(0).tolist())
            active = every[(ch[:, 0] > tol_p) | (ch[:, 1] > tol_s)]
            if len(active) == 0:
                break
        p, s = (self.crop(g).clone() for g in self.G)
        return p, s, {"iterations": it, "sweeps": solves / self.n, "ring_change": hist, "converged": len(active) == 0}
