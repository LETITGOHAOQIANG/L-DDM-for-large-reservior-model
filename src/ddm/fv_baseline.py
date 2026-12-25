"""
Baseline without learning: the same single-phase problem solved by finite volumes on the GPU.

    python -m src.ddm.fv_baseline --working_dir s1 --case TARGET_1000 [--tol 1e-4] [--steps N]

TPFA, implicit in time (one step per report step), upstream mobility 1 / (Bo mu), rock and oil
compressibility, Peaceman wells without crossflow. Outer iterations (accumulation linearised by
Newton, mobility lagged, so the matrix is symmetric) with Jacobi-preconditioned CG, float64, PyTorch.
Any learned solver has to be faster than this at the same accuracy. The residual is also the one a
physics loss would use, so its agreement with tNavigator is a check of that discretisation.

Written to runs/<wd>/ddm/<case>/fv_cg/: summary.json, ddm.log
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import torch

from src.ddm.run import tnav_times
from src.geology.config import GeologyConfig, load_yaml, run_config
from src.simulation.eclipse import SimulationConfig
from src.simulation.wells import CDARCY, connection_factor
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


class FV:
    def __init__(self, perm, poro, gcfg, scfg, dev):
        g, f = gcfg.grid, scfg.fluid
        k = torch.as_tensor(perm, dtype=torch.float64, device=dev)
        self.tx = CDARCY * g.dy_m * g.dz_m / g.dx_m * 2 / (1 / k[:-1] + 1 / k[1:])
        self.ty = CDARCY * g.dx_m * g.dz_m / g.dy_m * 2 / (1 / k[:, :-1] + 1 / k[:, 1:])
        self.pv = torch.as_tensor(poro, dtype=torch.float64, device=dev) * g.dx_m * g.dy_m * g.dz_m
        tab = np.asarray(f.bo_table, float)
        self.pt = torch.as_tensor(tab[:, 0], dtype=torch.float64, device=dev).contiguous()
        self.bt = torch.as_tensor(1.0 / tab[:, 1], dtype=torch.float64, device=dev)
        self.mu, self.cr, self.pref = float(f.mu_oil_cp), float(f.c_rock_1_bar), float(scfg.schedule.p_init_bar)

    def b(self, p):
        """1 / Bo and its derivative (linear between table points, as PVDO)."""
        i = (torch.searchsorted(self.pt, p.contiguous()) - 1).clamp(0, len(self.pt) - 2)
        sl = (self.bt[i + 1] - self.bt[i]) / (self.pt[i + 1] - self.pt[i])
        return self.bt[i] + sl * (p - self.pt[i]), sl

    def acc(self, p):
        b, db = self.b(p)
        x = self.cr * (p - self.pref)
        m, dm = 1 + x + 0.5 * x * x, self.cr * (1 + x)
        return self.pv * m * b, self.pv * (dm * b + m * db)

    def step(self, p0, wi, bhp, dt, tol, p_init=None, max_outer=8, dp_tol=1e-2):
        """wi, bhp maps (0 where there is no open well). Returns p, outer iterations, CG iterations."""
        a0, _ = self.acc(p0)
        p, ncg = (p0.clone() if p_init is None else p_init.clone()), 0
        for it in range(1, max_outer + 1):
            a, da = self.acc(p)
            lam = self.b(p)[0] / self.mu
            Tx = self.tx * torch.where(p[:-1] >= p[1:], lam[:-1], lam[1:])
            Ty = self.ty * torch.where(p[:, :-1] >= p[:, 1:], lam[:, :-1], lam[:, 1:])
            W = wi * lam * (p > bhp)
            fx, fy, r = Tx * (p[1:] - p[:-1]), Ty * (p[:, 1:] - p[:, :-1]), (a0 - a) / dt - W * (p - bhp)
            r[:-1] += fx; r[1:] -= fx; r[:, :-1] += fy; r[:, 1:] -= fy
            D = da / dt + W
            D[:-1] += Tx; D[1:] += Tx; D[:, :-1] += Ty; D[:, 1:] += Ty
            x, z = torch.zeros_like(p), r / D
            d, rz = z.clone(), (r * z).sum()
            if it == 1:
                stop = tol * float(r.norm())
            for c in range(5000):
                if c % 10 == 0 and float(r.norm()) <= stop:
                    break
                q = D * d
                q[:-1] -= Tx * d[1:]; q[1:] -= Tx * d[:-1]; q[:, :-1] -= Ty * d[:, 1:]; q[:, 1:] -= Ty * d[:, :-1]
                al = rz / (d * q).sum()
                x += al * d; r -= al * q
                z = r / D
                rn = (r * z).sum()
                d = z + (rn / rz) * d
                rz = rn
            ncg += c
            p = p + x
            if float(x.abs().max()) < dp_tol:
                break
        return p, it, ncg


def main():
    ap = argparse.ArgumentParser(description="GPU finite-volume baseline (Jacobi-CG)")
    ap.add_argument("--working_dir", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--config_dir", default="config")
    ap.add_argument("--tol", type=float, default=1e-4, help="CG tolerance relative to the first residual of the step")
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args()
    wd = a.working_dir
    gcfg = GeologyConfig(run_config(wd, "geology.yaml", a.config_dir), f"runs/{wd}")
    scfg = SimulationConfig(run_config(wd, "simulation.yaml", a.config_dir))
    load_yaml(wd, "ddm.yaml", a.config_dir)
    tdir = gcfg.working_dir / "targets" / a.case
    out = gcfg.working_dir / "ddm" / a.case / "fv_cg"
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out / "ddm.log")
    log_section(logger, f"Finite-volume baseline: {a.case}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

    inp = np.load(tdir / "inputs.npz")
    perm, I, J = inp["permx"], inp["well_i"], inp["well_j"]
    F = FV(perm, inp["poro"], gcfg, scfg, dev)
    f64 = lambda v: torch.as_tensor(v, dtype=torch.float64, device=dev)  # noqa: E731
    cf, bhp, op = f64(connection_factor(perm[I, J], gcfg, scfg)), f64(inp["bhp"]), torch.as_tensor(inp["open"], device=dev)
    ti, tj = torch.as_tensor(I, device=dev), torch.as_tensor(J, device=dev)
    dt = float(scfg.schedule.dt_days)
    nt = min(a.steps or int(scfg.schedule.n_steps), int(scfg.schedule.n_steps))
    p0 = torch.full(perm.shape, float(scfg.schedule.p_init_bar), dtype=torch.float64, device=dev)

    def controls(t):
        w, b, o = torch.zeros_like(p0), torch.zeros_like(p0), op[:, t]
        w[ti[o], tj[o]], b[ti[o], tj[o]] = cf[o], bhp[o, t]
        return w, b

    F.step(p0, *controls(0), dt, a.tol)                         # warm-up, not timed
    p, P, Q, n_out, n_cg, tot = p0, [], [], [], [], 0.0
    for t in range(nt):
        sync(); s0 = time.perf_counter()
        w, b = controls(t)
        p, o, c = F.step(p, w, b, dt, a.tol)
        pw = p[ti, tj]
        q = cf * op[:, t] * F.b(pw)[0] / F.mu * (pw - bhp[:, t]).clamp_min(0)
        sync(); tot += time.perf_counter() - s0
        n_out.append(o); n_cg.append(c); Q.append(q.cpu().numpy()); P.append(p.float().cpu().numpy())
    Q = np.stack(Q, 1)
    a0, a1 = float(F.acc(p0)[0].sum()), float(F.acc(p)[0].sum())
    mb = (a0 - a1 - Q.sum() * dt) / (Q.sum() * dt)
    s = {"case": a.case, "device": name, "steps": nt, "tol": a.tol, "solve_s": tot, "outer": n_out, "cg": n_cg, "mass_balance_error": mb}
    logger.info(f"device: {name}; {perm.shape[0]} x {perm.shape[1]} cells, {nt} steps; solve {tot:.2f} s; per step {np.mean(n_out):.1f} "
                f"outer and {np.mean(n_cg):.0f} CG iterations; mass balance error {mb:+.1e}")
    if (tdir / "reference.npz").exists():
        ref = np.load(tdir / "reference.npz")
        md = "gpu" if "PRESSURE_gpu" in ref.files else "cpu"
        PR, idx, qr = ref[f"PRESSURE_{md}"], {int(x): k for k, x in enumerate(ref["p_steps"])}, ref[f"WOPR_{md}"][:, :nt]
        s["pressure"] = {}
        for t in range(1, nt + 1):
            if t in idx:
                e = P[t - 1] - PR[idx[t]]
                s["pressure"][t] = {"rmse_bar": float(np.sqrt((e.astype(float) ** 2).mean())), "bias_bar": float(e.mean(dtype=float)),
                                    "max_abs_bar": float(np.abs(e).max())}
        for t in ([min(s["pressure"]), max(s["pressure"])] if s["pressure"] else []):
            m = s["pressure"][t]
            logger.info(f"pressure vs tNavigator, step {t}: RMSE {m['rmse_bar']:.3f}, bias {m['bias_bar']:+.3f}, max {m['max_abs_bar']:.2f} bar")
        m = qr > 1
        r = np.abs(Q[m] - qr[m]) / qr[m]
        s["rates"] = {"median": float(np.median(r)), "p95": float(np.percentile(r, 95)), "field_cum": float(abs(Q.sum() - qr.sum()) / qr.sum())}
        logger.info(f"well rates: median {s['rates']['median']:.2e}, P95 {s['rates']['p95']:.2e}; cumulative oil {s['rates']['field_cum']:.2e}")
    for md in ("cpu", "gpu"):
        tm = tnav_times(tdir / md / "tnav.log")
        if "solve" in tm:
            logger.info(f"tNavigator {md} ({tm.get('gpu', 'CPU')}): solve {tm['solve']} s")
    (out / "summary.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
