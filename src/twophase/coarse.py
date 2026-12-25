"""
Coarse pressure correction: the second level of the two-phase Schwarz iteration.

The learned local solver is accurate but not conservative. Its small smooth pressure errors are amplified by the
iteration (a 60-day step is nearly steady state) and every injector then injects too little. The total-volume balance

    sum_j T_ij lambda_t,up (p_j - p_i) + W_i lambda_t,i (BHP_i - p_i) = 0

(the storage at the end of a 60-day step is small; a backward difference over the whole step overestimates it and made the
test worse) is therefore imposed on the smooth part of p only: p <- p + P e with bilinear hat functions P every `spacing` cells and

    (P^T A P) e = P^T r,       r = residual of the balance at the present p, Sw.

The coarse matrix (9-point) is assembled once per time step and factorised (or solved by CG with one more level on very large models).
Nothing is trained and the fine scale stays that of the network.
"""

from __future__ import annotations

import torch

C_DARCY = 0.00852702            # mD m bar / cP -> m3/d


class CoarseCorrection:
    def __init__(self, perm, cf, cell, relperm, mu, spacing=40, device="cpu", dense_max=4000):
        """perm (mD), cf (connection factor map): (nx, ny). cell = (dx, dy, dz). relperm = (Sw, krw, kro) table. mu = (water, oil)."""
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        k, (dx, dy, dz) = t(perm), cell
        self.tx = C_DARCY * dz * dy / dx * 2 / (1 / k[:-1] + 1 / k[1:])
        self.ty = C_DARCY * dz * dx / dy * 2 / (1 / k[:, :-1] + 1 / k[:, 1:])
        self.cf, self.tab, self.mu, self.dense_max = t(cf), [t(x) for x in relperm], mu, dense_max
        self.Px, self.Py = (self._hats(n, spacing, device) for n in k.shape)
        self.shape = (self.Px.shape[1], self.Py.shape[1])
        self.L = None

    @staticmethod
    def _hats(n, H, dev):
        m = max(1, round(n / H))
        x = (torch.arange(n, device=dev) + 0.5) / n * m
        return (1 - (x[:, None] - torch.arange(m + 1, device=dev)[None]).abs()).clamp_min(0).float()

    def mobility(self, s):
        sw, kw, ko = self.tab
        i = torch.searchsorted(sw, s.contiguous()).clamp(1, len(sw) - 1)
        w = ((s - sw[i - 1]) / (sw[i] - sw[i - 1])).clamp(0, 1)
        return (kw[i - 1] + w * (kw[i] - kw[i - 1])) / self.mu[0] + (ko[i - 1] + w * (ko[i] - ko[i - 1])) / self.mu[1]

    def set_wells(self, bhp, prod, inj):
        """Wells flowing in this step (maps); forces a new coarse matrix."""
        self.bhp, self.prod, self.inj, self.L = bhp, prod, inj, None

    def _coef(self, p, lam):
        gx = self.tx * torch.where(p[:-1] >= p[1:], lam[:-1], lam[1:])
        gy = self.ty * torch.where(p[:, :-1] >= p[:, 1:], lam[:, :-1], lam[:, 1:])
        # linear well term, no check of the flow direction: at the solution every flowing well is on the right side of its
        # BHP, and dropping a well because of a temporary pressure error would make the correction overshoot
        w = self.cf * lam * (self.prod + self.inj)
        return gx, gy, w

    @staticmethod
    def _apply(co, v):
        gx, gy, w = co
        r = w * v
        f = gx * (v[:-1] - v[1:]); r[:-1] += f; r[1:] -= f
        f = gy * (v[:, :-1] - v[:, 1:]); r[:, :-1] += f; r[:, 1:] -= f
        return r

    def residual(self, p, s):
        """Inflow minus outflow of every cell (m3/d); 0 for a balanced field."""
        co = self._coef(p, self.mobility(s))
        return co[2] * self.bhp - self._apply(co, p), co

    def restrict(self, r):
        return self.Px.T @ r @ self.Py

    @staticmethod
    def _probe(op, shape, dev):
        """9-point matrix of the operator op as a stencil, from 9 probes (hat functions three nodes apart do not interact)."""
        a, b = shape
        I, J = torch.meshgrid(torch.arange(a, device=dev), torch.arange(b, device=dev), indexing="ij")
        st = torch.zeros(3, 3, a, b, device=dev)                               # coupling of node (i, j) with (i + di - 1, j + dj - 1)
        for ca in range(3):
            for cb in range(3):
                y = op(((I % 3 == ca) & (J % 3 == cb)).float())
                di, dj = (ca - I + 1) % 3, (cb - J + 1) % 3
                ok = (I + di - 1 >= 0) & (I + di - 1 < a) & (J + dj - 1 >= 0) & (J + dj - 1 < b)
                st[di[ok], dj[ok], I[ok], J[ok]] = y[ok]
        return st

    @staticmethod
    def _inverse(st):
        a, b = st.shape[2:]
        I, J = torch.meshgrid(torch.arange(a, device=st.device), torch.arange(b, device=st.device), indexing="ij")
        A, row = torch.zeros(a * b, a * b, dtype=torch.float64, device=st.device), I * b + J
        for di in range(3):
            for dj in range(3):
                ok = (I + di - 1 >= 0) & (I + di - 1 < a) & (J + dj - 1 >= 0) & (J + dj - 1 < b)
                A[row[ok], ((I + di - 1) * b + J + dj - 1)[ok]] = st[di, dj][ok].double()
        A = 0.5 * (A + A.T)
        A.diagonal().add_(1e-6 * A.diagonal().mean())
        return torch.linalg.inv(A).float()

    def _assemble(self, co):
        dev = self.Px.device
        self.stencil = self._probe(lambda e: self.restrict(self._apply(co, self.Px @ e @ self.Py.T)), self.shape, dev)
        self.diag = self.stencil[1, 1] + 1e-6 * self.stencil[1, 1].mean()
        if self.shape[0] * self.shape[1] <= self.dense_max:
            self.L = self._inverse(self.stencil)
            return
        self.L = "cg"                                                          # preconditioner: Jacobi + a third level of <= 1600 nodes
        q = max(2, -(-max(self.shape) // 40))
        self.Q = []
        for n in self.shape:
            m = max(1, (n - 1) // q)
            x = torch.arange(n, device=dev) / (n - 1) * m
            self.Q.append((1 - (x[:, None] - torch.arange(m + 1, device=dev)[None]).abs()).clamp_min(0).float())
        Qx, Qy = self.Q
        self.L3 = self._inverse(self._probe(lambda e: Qx.T @ self._coarse_apply(Qx @ e @ Qy.T) @ Qy, (Qx.shape[1], Qy.shape[1]), dev))

    def _precondition(self, r):
        Qx, Qy = self.Q
        c = Qx.T @ r @ Qy
        return r / self.diag + Qx @ (self.L3 @ c.reshape(-1)).view(c.shape) @ Qy.T

    def _coarse_apply(self, e):
        z = torch.nn.functional.pad(e, (1, 1, 1, 1))
        a, b = self.shape
        return sum(self.stencil[i, j] * z[i:i + a, j:j + b] for i in range(3) for j in range(3))

    def solve(self, rc):
        if not isinstance(self.L, str):
            return (self.L @ rc.reshape(-1)).view(self.shape)
        x, r = torch.zeros_like(rc), rc.clone()
        z = self._precondition(r); d = z.clone(); rz = (r * z).sum(); r0 = rc.norm()
        for i in range(200):
            q = self._coarse_apply(d); al = rz / (d * q).sum(); x += al * d; r -= al * q
            if i % 5 == 4 and bool(r.norm() < 1e-3 * r0):            # the correction is repeated in every iteration
                break
            z = self._precondition(r); n = (r * z).sum(); d = z + n / rz * d; rz = n
        self.cg_iter = i + 1
        return x

    @torch.no_grad()
    def __call__(self, p, s, repeat=2):
        """Corrected pressure. The upwinding makes the balance nonlinear, hence `repeat`."""
        for _ in range(repeat):
            r, co = self.residual(p, s)
            if self.L is None:
                self._assemble(co)
            p = p + self.Px @ self.solve(self.restrict(r)) @ self.Py.T
        return p
