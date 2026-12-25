"""
Physics loss of the local solver: residual of the implicit single-phase finite-volume equations
on a patch, for one report step (TPFA, upstream mobility 1 / (Bo mu), oil and rock compressibility,
Peaceman wells without crossflow - the equations tNavigator solves).

    R_i = [acc_i(p) - acc_i(p_prev)] / dt - sum_j T_ij lam_up (p_j - p_i) + CF lam (p - BHP)+

Two terms, both in bar:
  cell     R_i / D_i, D = diagonal of the Jacobian: local (short-wave) errors
  balance  sum_block R / sum_block (d acc / dp / dt): mass balance of blocks of the interior
           (whole interior, 2 x 2 and 6 x 6 blocks). A smooth pressure error of e bar gives
           R_i / D_i of only ~0.003 e, but a balance error of ~e: this term is the one that
           acts on the slow drift of the L-DDM in time.
Float64 inside. Assumes kx = ky and dx = dy (patches are rotated in the augmentation).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.simulation.wells import CDARCY

BLOCKS = (1, 2, 6)


class Physics:
    def __init__(self, gcfg, scfg, dev):
        g, f = gcfg.grid, scfg.fluid
        if g.dx_m != g.dy_m:
            raise ValueError("physics loss assumes dx = dy")
        tab = np.asarray(f.bo_table, float)
        self.pt = torch.as_tensor(tab[:, 0], dtype=torch.float64, device=dev).contiguous()
        self.bt = torch.as_tensor(1.0 / tab[:, 1], dtype=torch.float64, device=dev)
        self.mu, self.cr, self.pref = float(f.mu_oil_cp), float(f.c_rock_1_bar), float(scfg.schedule.p_init_bar)
        self.dt, self.tc, self.vol = float(scfg.schedule.dt_days), 2 * CDARCY * g.dz_m, g.dx_m * g.dy_m * g.dz_m

    def b(self, p):
        i = (torch.searchsorted(self.pt, p.contiguous()) - 1).clamp(0, len(self.pt) - 2)
        sl = (self.bt[i + 1] - self.bt[i]) / (self.pt[i + 1] - self.pt[i])
        return self.bt[i] + sl * (p - self.pt[i]), sl

    def acc(self, p):
        b, db = self.b(p)
        x = self.cr * (p - self.pref)
        m, dm = 1 + x + 0.5 * x * x, self.cr * (1 + x)
        return m * b, dm * b + m * db

    def terms(self, raw, p):
        """raw: patch dict (B, P, P), p: pressure (B, P, P). Returns the cell term (B, P-2, P-2) and
        the balance terms, list of (B, n, n), all in bar."""
        k, pv, pp = raw["perm"].double(), raw["poro"].double() * self.vol, raw["p_prev"].double()
        p = p.double()
        a, da = self.acc(p)
        lam = self.b(p)[0] / self.mu
        ki = 1.0 / k
        tx = self.tc / (ki[:, :-1] + ki[:, 1:]) * torch.where(p[:, :-1] >= p[:, 1:], lam[:, :-1], lam[:, 1:])
        ty = self.tc / (ki[:, :, :-1] + ki[:, :, 1:]) * torch.where(p[:, :, :-1] >= p[:, :, 1:], lam[:, :, :-1], lam[:, :, 1:])
        fx, fy = tx * (p[:, 1:] - p[:, :-1]), ty * (p[:, :, 1:] - p[:, :, :-1])
        W = raw["well_cf"].double() * raw["well_mask"].double() * lam
        s = slice(1, -1)
        q = (W * (p - raw["bhp"].double()).clamp_min(0))[:, s, s]
        c = (pv * da / self.dt)[:, s, s]
        R = (pv * (a - self.acc(pp)[0]) / self.dt)[:, s, s] + q
        R = R - (fx[:, 1:, s] - fx[:, :-1, s]) - (fy[:, s, 1:] - fy[:, s, :-1])
        D = c + W[:, s, s] + tx[:, 1:, s] + tx[:, :-1, s] + ty[:, s, 1:] + ty[:, s, :-1]
        bal = [(F.adaptive_avg_pool2d(R[:, None], n) / F.adaptive_avg_pool2d(c[:, None], n))[:, 0] for n in BLOCKS]
        return R / D.detach(), bal


@torch.no_grad()
def label_check(phys, data, bs=256):
    """Mass-balance error [bar] of the simulator labels themselves, per patch (whole interior)."""
    out = []
    for s in range(0, data.n, bs):
        raw = data.batch(torch.arange(s, min(s + bs, data.n), device=data.X.device))
        out.append(phys.terms(raw, raw["p_next"])[1][0].abs().view(-1))
    return torch.cat(out)
