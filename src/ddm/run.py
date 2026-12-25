"""
Step 3c - solve a large target case with the L-DDM and compare with tNavigator.

    python -m src.ddm.run --working_dir s1 --case TARGET_1000 --run_name unet_k
    ... --steps 3                 only the first 3 report steps (quick check)
    ... --true_prev               p(t-1) of every step from tNavigator instead of the L-DDM
                                  (one-step error, no accumulation in time; needs all steps in reference.npz)
    ... --overlap / --tol / --init / --tag     override ddm.yaml, write to another folder

Reads targets/<case>/inputs.npz, local/<run_name>/best.pt and, if present, targets/<case>/reference.npz.
Timing: "solve" = everything between the initial state and the last p(t) on the GPU (control maps,
Schwarz iterations, Peaceman rates); reading inputs, model loading, warm-up and writing are separate.
It is compared with the tNavigator solve time = "Total calculating elapsed" - "Results Writing Time".

Written to runs/<wd>/ddm/<case>/<run_name>[_tag]/:
    result.npz      time, WOPR (nw, T), FOPR (T,), p_steps, PRESSURE (k, nx, ny)
    summary.json, ddm.log, figures/ maps, history, field_rate, wells_WOPR, rates (.png + .pdf)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time

import numpy as np
import torch

from src.ddm import plots
from src.ddm.solver import SchwarzSolver
from src.geology.config import GeologyConfig, load_yaml, run_config
from src.local.data import C_IN, Normaliser, load_meta
from src.local.model import LocalSolver
from src.simulation.eclipse import SimulationConfig
from src.simulation.plots import rate_check, well_curves
from src.simulation.wells import connection_factor, peaceman_rate
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


class NetLocal:
    """The trained network as local solver of SchwarzSolver.step."""

    def __init__(self, model, norm, amp):
        self.model, self.norm, self.amp = model, norm, amp

    def __call__(self, perm, poro, p_prev, p_ring, bhp, well, cf, ids):
        x, ext = self.norm.features(perm, poro, p_prev, p_ring, bhp, well, cf)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            dp = self.model(x, ext, self.norm.ring)
        return p_prev + dp.float() * self.norm.dp_std


def tnav_times(log):
    """Timing table of tnav.log in s: total, reading, calc, writing, solve = calc - writing; GPU name."""
    if not log.exists():
        return {}
    txt = log.read_text(errors="replace")
    out = {}
    for k, key in (("total", "Total elapsed"), ("reading", "Reading elapsed"),
                   ("calc", "Total calculating elapsed"), ("writing", "Total Results Writing Time")):
        m = re.findall(r"\|\s*" + key + r"\s*\|\s*(?:(\d+)d\s*)?(\d+)\.(\d+)\.(\d+)\s*\|", txt)
        if m:
            d, h, mi, s = (int(x or 0) for x in m[-1])
            out[k] = 86400 * d + 3600 * h + 60 * mi + s
    if "calc" in out:
        out["solve"] = out["calc"] - out.get("writing", 0)
    g = re.search(r"PCI:.*?'([^']+)'", txt)
    if g:
        out["gpu"] = g.group(1)
    return out


def main():
    p = argparse.ArgumentParser(description="L-DDM on a target case")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--run_name", required=True, help="local solver, runs/<wd>/local/<run_name>")
    p.add_argument("--config_dir", default="config")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--true_prev", action="store_true")
    p.add_argument("--overlap", type=int, default=None)
    p.add_argument("--tol", type=float, default=None)
    p.add_argument("--init", choices=["prev", "extrap"], default=None)
    p.add_argument("--tag", default=None)
    a = p.parse_args()

    wd = a.working_dir
    cfg = load_yaml(wd, "ddm.yaml", a.config_dir)
    for k, v in (("overlap", a.overlap), ("tol_bar", a.tol), ("init", a.init)):
        if v is not None:
            cfg[k] = v
    gcfg = GeologyConfig(run_config(wd, "geology.yaml", a.config_dir), f"runs/{wd}")
    scfg = SimulationConfig(run_config(wd, "simulation.yaml", a.config_dir))
    root = gcfg.working_dir
    tdir = root / "targets" / a.case
    out = root / "ddm" / a.case / (a.run_name + (f"_{a.tag}" if a.tag else "") + ("_trueprev" if a.true_prev else ""))
    (out / "figures").mkdir(parents=True, exist_ok=True)
    setup_logging(out / "ddm.log")
    log_section(logger, f"L-DDM: {a.case}, local solver {a.run_name}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    if dev.type == "cpu":
        logger.warning("no GPU in this session: the timing is meaningless and large cases will be very slow")
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

    # --- inputs and network ------------------------------------------------------------------
    t0 = time.perf_counter()
    inp = np.load(tdir / "inputs.npz")
    perm, poro = inp["permx"], inp["poro"]
    I, J, wells = inp["well_i"], inp["well_j"], [str(x) for x in inp["wells"]]
    bhp, op = inp["bhp"], inp["open"]
    nx, ny = perm.shape
    T = int(scfg.schedule.n_steps)
    nt = min(a.steps or T, T)
    cf = connection_factor(perm[I, J], gcfg, scfg).astype(np.float32)
    cf_map = np.zeros((nx, ny), np.float32)
    cf_map[I, J] = cf
    ck = torch.load(root / "local" / a.run_name / "best.pt", map_location=dev, weights_only=False)
    if "perm_stats" not in ck:
        raise SystemExit(f"{a.run_name} was trained with the older ln k input")
    meta = load_meta(root / "patches")
    P = int(meta["P"])
    norm = Normaliser(meta, ck["cfg"], P, dev, ck["perm_stats"])
    model = LocalSolver(ck["cfg"]["model"], C_IN).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    amp = cfg.get("amp", "bf16") == "bf16" and dev.type == "cuda"
    local = NetLocal(model, norm, amp)
    S = SchwarzSolver(perm, poro, cf_map, P, int(cfg["overlap"]), int(cfg["pad"]), dev)
    t_read = time.perf_counter() - t0
    logger.info(f"device: {gpu}; {nx} x {ny} cells, {len(wells)} wells, {nt} report steps; {S.n} subdomains "
                f"({S.m[0]} x {S.m[1]}) of {P}^2, overlap {cfg['overlap']}, tol {cfg['tol_bar']} bar, first guess: {cfg['init']}")

    rp = tdir / "reference.npz"
    ref, mode, Pref, ref_idx = None, None, None, {}
    if rp.exists():
        ref = np.load(rp)
        mode = "gpu" if "PRESSURE_gpu" in ref.files else "cpu"
        Pref = ref[f"PRESSURE_{mode}"]
        ref_idx = {int(s): k for k, s in enumerate(ref["p_steps"])}
    if a.true_prev and (ref is None or any(t not in ref_idx for t in range(nt))):
        raise SystemExit("--true_prev needs every report step in reference.npz")
    keep = sorted(s for s in (ref_idx or {nt: 0}) if 1 <= s <= nt)
    if nt not in keep:
        keep.append(nt)

    # warm-up of the GPU kernels (not timed)
    B = int(cfg["batch_size"])
    ti, tj = torch.as_tensor(I, device=dev), torch.as_tensor(J, device=dev)
    pt = torch.full((nx, ny), float(scfg.schedule.p_init_bar), device=dev)
    zero = torch.zeros((nx, ny), device=dev)
    b0, w0 = zero.clone(), zero.clone()
    o0 = np.where(op[:, 0])[0]
    b0[I[o0], J[o0]] = torch.as_tensor(bhp[o0, 0], dtype=torch.float32, device=dev)
    w0[I[o0], J[o0]] = 1.0
    for _ in range(2):          # a complete throw-away step: the shrinking batches of the last iterations too
        S.step(local, pt, b0, w0, tol=float(cfg["tol_bar"]), max_iter=int(cfg["max_iter"]), batch=B)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # --- time loop ---------------------------------------------------------------------------
    bt, ot = torch.as_tensor(bhp, dtype=torch.float32, device=dev), torch.as_tensor(op, device=dev)
    maps, pw, infos, t_copy, dt_step = {}, [], [], 0.0, []
    prev2 = None
    sync()
    for t in range(1, nt + 1):
        if a.true_prev:
            pt = torch.as_tensor(Pref[ref_idx[t - 1]], dtype=torch.float32, device=dev)
        sync()
        s0 = time.perf_counter()
        o = ot[:, t - 1]
        bm, wm = torch.zeros((nx, ny), device=dev), torch.zeros((nx, ny), device=dev)
        bm[ti[o], tj[o]], wm[ti[o], tj[o]] = bt[o, t - 1], 1.0
        guess = 2.0 * pt - prev2 if (cfg["init"] == "extrap" and prev2 is not None and not a.true_prev) else None
        new, info = S.step(local, pt, bm, wm, guess, float(cfg["tol_bar"]), int(cfg["max_iter"]), B)
        prev2, pt = pt, new
        pw.append(new[ti, tj].cpu().numpy())
        sync()
        dt_step.append(time.perf_counter() - s0)
        infos.append(info)
        if t in keep:
            s1 = time.perf_counter()
            maps[t] = new.cpu().numpy()
            t_copy += time.perf_counter() - s1
        if not info["converged"]:
            logger.warning(f"  step {t}: not converged after {info['iterations']} iterations "
                           f"(largest ring change {info['ring_change'][-1]:.3f} bar)")
        if t <= 3 or t % 6 == 0 or t == nt:
            logger.info(f"  step {t:3d}: {info['iterations']:2d} iterations, {info['sweeps']:.2f} sweeps, {dt_step[-1]:.2f} s")
    s1 = time.perf_counter()
    q = peaceman_rate(np.stack(pw, 1), bhp[:, :nt], cf[:, None], scfg) * op[:, :nt]
    t_rate = time.perf_counter() - s1
    t_solve = sum(dt_step) + t_rate
    mem = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan")
    s1 = time.perf_counter()
    np.savez(out / "result.npz", time=scfg.times[:nt], WOPR=q.astype(np.float32), FOPR=q.sum(0), wells=np.array(wells),
             p_steps=np.array(keep), PRESSURE=np.stack([maps[s] for s in keep]))
    t_write = time.perf_counter() - s1 + t_copy
    sw = [i["sweeps"] for i in infos]
    it = [i["iterations"] for i in infos]
    summ = {"case": a.case, "run_name": a.run_name, "config": cfg, "device": gpu, "steps": nt, "subdomains": S.n,
            "time_s": {"read": t_read, "solve": t_solve, "write": t_write}, "gpu_mem_gb": mem,
            "sweeps": sw, "iterations": it, "all_converged": all(i["converged"] for i in infos)}
    logger.info(f"solve {t_solve:.1f} s ({t_solve / nt:.2f} s per step, {np.mean(sw):.2f} sweeps per step); read {t_read:.1f} s, "
                f"write {t_write:.1f} s; peak GPU memory {mem:.1f} GB")

    # --- comparison --------------------------------------------------------------------------
    fd = out / "figures"
    tt = scfg.times[:nt]
    es, rm, re_w = [], [], []
    if ref is not None:
        acc = {}
        for s in keep:
            if s not in ref_idx:
                continue
            R = Pref[ref_idx[s]]
            e = maps[s] - R
            es.append(s)
            rm.append(float(np.sqrt((e.astype(np.float64) ** 2).mean())))
            acc[s] = {"rmse_bar": rm[-1], "p99_abs_bar": float(np.percentile(np.abs(e), 99)), "max_abs_bar": float(np.abs(e).max()),
                      "bias_bar": float(e.mean(dtype=np.float64)), "rel_l2_p": float(np.linalg.norm(e) / np.linalg.norm(R)),
                      "rel_l2_drawdown": float(np.linalg.norm(e) / np.linalg.norm(R - scfg.schedule.p_init_bar))}
        summ["pressure"] = acc
        for s in ([es[0], es[-1]] if len(es) > 1 else es):
            m = acc[s]
            logger.info(f"pressure, step {s}: RMSE {m['rmse_bar']:.3f}, bias {m['bias_bar']:+.3f}, P99 {m['p99_abs_bar']:.3f}, max "
                        f"{m['max_abs_bar']:.2f} bar; relative L2 of the drawdown {m['rel_l2_drawdown']:.2e}")
        qr = ref[f"WOPR_{mode}"][:, :nt]
        for t in range(nt):
            m = qr[:, t] > 1.0
            re_w.append(float(np.median(np.abs(q[m, t] - qr[m, t]) / qr[m, t])) if m.any() else np.nan)
        m = qr > 1.0
        r = np.abs(q[m] - qr[m]) / qr[m]
        ft = np.abs(q.sum(0) - qr.sum(0)) / qr.sum(0)
        summ["rates"] = {"median": float(np.median(r)), "p95": float(np.percentile(r, 95)), "field_rate_max": float(ft.max()),
                         "field_cum": float(abs(q.sum() - qr.sum()) / qr.sum())}
        logger.info(f"well rates vs tNavigator WOPR (q > 1 m3/d): relative error median {np.median(r):.2e}, P95 {np.percentile(r, 95):.2e}; "
                    f"field rate max {ft.max():.2e}, cumulative oil {summ['rates']['field_cum']:.2e}")
        pick = sorted({es[0], es[len(es) // 2], es[-1]}) if es else []
        if pick:
            plots.compare_maps([Pref[ref_idx[s]] for s in pick], [maps[s] for s in pick], [f"t = {tt[s - 1]:.0f} d" for s in pick],
                               fd / "maps", I, J, int(cfg.get("max_plot_px", 1000)))
        show = [wells[k] for k in np.linspace(0, len(wells) - 1, 9).astype(int)]
        well_curves(tt, qr, wells, show, fd / "wells_WOPR", "WOPR", extra=q, extra_label="L-DDM")
        plots.field_rate(tt, qr.sum(0), q.sum(0), fd / "field_rate")
        rate_check(qr, q, fd / "rates", ylabel="WOPR, L-DDM (m³/d)")
        summ["tnavigator"] = {}
        for md in ("cpu", "gpu"):
            tm = tnav_times(tdir / md / "tnav.log")
            if "solve" not in tm:
                continue
            summ["tnavigator"][md] = tm
            msg = f"tNavigator {md} ({tm.get('gpu', 'CPU')}): solve {tm['solve']} s, total {tm['total']} s"
            if nt == T and dev.type == "cuda":
                msg += f"; L-DDM solve is {tm['solve'] / t_solve:.2f} x as fast"
                if md == "gpu" and tm.get("gpu", "").split("-")[0].split(" ")[:2] != gpu.split("-")[0].split(" ")[:2]:
                    msg += f" (DIFFERENT GPU: L-DDM on {gpu}, not a fair ratio)"
            logger.info(msg)
    plots.history(np.arange(1, nt + 1), sw, it, es, rm, np.arange(1, len(re_w) + 1), re_w, fd / "history")
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    logger.info(f"written {out}")


if __name__ == "__main__":
    main()
