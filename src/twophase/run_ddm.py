"""
Solve a large two-phase target case with the L-DDM and compare with tNavigator.

    python -m src.twophase.run_ddm --working_dir w1 --case TARGET_1000 --run_name unet2p
    ... --true_prev     p and Sw at t-1 of every step from tNavigator: one-step error without accumulation in time
    ... --steps N | --overlap | --tol | --tol_sw | --init | --tag

Injectors follow tNavigator: an injector whose cell pressure exceeds its BHP is shut ("negative rate") and stays shut
until its next control change; the subdomains around it are then solved again. Shutting one well lowers the pressure at
its neighbours, so only the worst well of every neighbourhood is shut at a time, and only if the pressure is more than
shut_margin_bar above the BHP: a small pressure error must not shut a strong injector for many steps, whereas a well
left open with p close to its BHP injects almost nothing.
    --shut rule | ref (tNavigator's shut wells, diagnosis only) | none
    --shut_margin X
    --coarse 0|1        coarse pressure correction (src/twophase/coarse.py), default from ddm.yaml: on
    --coarse_spacing N  cells between the nodes of the correction (default 20: a node on every well; 40: only midway between them)
Timing: "solve" = everything between the initial state and the last p, Sw (controls, iterations, rates), without reading
and writing; compared with "Total calculating elapsed" - "Results Writing Time" of tNavigator.
Written to runs/<wd>/ddm/<case>/<run_name>[_tag]/: result.npz, summary.json, ddm.log, figures/.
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
from src.twophase import plots
from src.twophase.coarse import CoarseCorrection
from src.twophase.evaluate import iou, load_solver
from src.twophase.model import TwoPhaseConfig, bw, connection_factor, kr_table, well_rates
from src.twophase.schwarz import Schwarz2P
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)
Q = ("WOPR", "WWPR", "WWIR")


def water_error(P0, S0, P1, S1, q, poro, gcfg, cfg):
    """Water in place change minus (injected - produced), relative to the injected water. Rates are known at the
    report times only (trapezoid), so tNavigator itself is not at zero: compare the two numbers."""
    g, dt = gcfg.grid, float(cfg.schedule.dt_days)

    def wip(p, s):
        x = cfg.fluid.c_rock_1_bar * (p.astype(float) - cfg.schedule.p_init_bar)
        return float((poro * g.dx_m * g.dy_m * g.dz_m * (1 + x + 0.5 * x * x) * s / bw(p, cfg)).sum())

    n = q[2].sum(0, dtype=float) - q[1].sum(0, dtype=float)
    return (wip(P1, S1) - wip(P0, S0) - dt * (n[0] + 0.5 * (n[1:] + n[:-1]).sum())) / max(dt * q[2].sum(dtype=float), 1e-9)


def main():
    ap = argparse.ArgumentParser(description="Two-phase L-DDM on a target case")
    ap.add_argument("--working_dir", required=True)
    ap.add_argument("--case", default="TARGET_1000")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--config_dir", default="config_2p")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--true_prev", action="store_true")
    ap.add_argument("--overlap", type=int, default=None)
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--tol_sw", type=float, default=None)
    ap.add_argument("--init", choices=["prev", "extrap"], default=None)
    ap.add_argument("--shut", choices=["rule", "ref", "none"], default="rule")
    ap.add_argument("--shut_margin", type=float, default=None)
    ap.add_argument("--coarse", type=int, choices=[0, 1], default=None)
    ap.add_argument("--coarse_spacing", type=int, default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    dc = load_yaml(a.working_dir, "ddm.yaml", a.config_dir)
    for k, v in (("overlap", a.overlap), ("tol_bar", a.tol), ("tol_sw", a.tol_sw), ("init", a.init), ("shut_margin_bar", a.shut_margin), ("coarse", a.coarse), ("coarse_spacing", a.coarse_spacing)):
        if v is not None:
            dc[k] = v
    dc.setdefault("shut_margin_bar", 3.0)
    dc.setdefault("coarse", 1)
    dc.setdefault("coarse_spacing", 20)
    dc["shut"] = a.shut
    cfg = TwoPhaseConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), f"runs/{a.working_dir}")
    root = gcfg.working_dir
    tdir, out = root / "targets" / a.case, root / "ddm" / a.case / (a.run_name + (f"_{a.tag}" if a.tag else "") + ("_trueprev" if a.true_prev else ""))
    (out / "figures").mkdir(parents=True, exist_ok=True)
    setup_logging(out / "ddm.log")
    log_section(logger, f"Two-phase L-DDM: {a.case}, local solver {a.run_name}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    if dev.type == "cpu":
        logger.warning("no GPU in this session: the timing is meaningless")

    inp = np.load(tdir / "inputs.npz")
    perm, poro, I, J, inj, bhp, op = (inp[k] for k in ("permx", "poro", "well_i", "well_j", "inj", "bhp", "open"))
    wells = [str(x) for x in inp["wells"]]
    nx, ny = perm.shape
    T = int(cfg.schedule.n_steps)
    nt = min(a.steps or T, T)
    cf = connection_factor(perm[I, J], gcfg, cfg).astype(np.float32)
    cfm = np.zeros((nx, ny), np.float32)
    cfm[I, J] = cf
    model, norm, ck = load_solver(root / "local" / a.run_name / "best.pt", dev)
    amp = dc.get("amp", "bf16") == "bf16" and dev.type == "cuda"

    def local(perm_, poro_, pp, sp, pr, sr, b, pm, im, c):
        x, ext = norm.features(perm_, poro_, pp, sp, pr, sr, b, pm, im, c)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            o = model(x, ext, norm.ring)
        return torch.stack(norm.physical(o, pp, sp), 1)

    S = Schwarz2P(perm, poro, cfm, norm.P, int(dc["overlap"]), int(dc["pad"]), dev)
    par = dict(tol_p=float(dc["tol_bar"]), tol_s=float(dc["tol_sw"]), max_iter=int(dc["max_iter"]), batch=int(dc["batch_size"]))
    logger.info(f"device: {gpu}; {nx} x {ny} cells, {len(wells)} wells, {nt} steps; {S.n} subdomains; overlap {dc['overlap']}, "
                f"tol {dc['tol_bar']} bar / {dc['tol_sw']} Sw, first guess {dc['init']}; injectors shut by: {a.shut}, margin {dc['shut_margin_bar']} bar; coarse pressure correction: "
                f"{'every ' + str(dc['coarse_spacing']) + ' cells' if dc['coarse'] else 'off'}; network epoch {ck['epoch']}")
    g = gcfg.grid
    CC = CoarseCorrection(perm, cfm, (g.dx_m, g.dy_m, g.dz_m), kr_table(cfg), (cfg.fluid.mu_water_cp, cfg.fluid.mu_oil_cp), int(dc["coarse_spacing"]), dev)
    S.coarse = CC if dc["coarse"] else None
    ref, mode, idx = None, None, {}
    if (tdir / "reference.npz").exists():
        ref = np.load(tdir / "reference.npz")
        mode = "gpu" if "PRESSURE_gpu" in ref.files else "cpu"
        Pr, Sr = ref[f"PRESSURE_{mode}"], np.clip(ref[f"SWAT_{mode}"], norm.lo, norm.hi)
        idx = {int(s): k for k, s in enumerate(ref["p_steps"])}
    if a.true_prev and any(t not in idx for t in range(nt)):
        raise SystemExit("--true_prev needs every report step in reference.npz")
    if a.shut == "ref" and ref is None:
        raise SystemExit("--shut ref needs reference.npz")

    f = lambda x, d=torch.float32: torch.as_tensor(x, dtype=d, device=dev)  # noqa: E731
    ti, tj, tinj, tb, to = f(I, torch.long), f(J, torch.long), f(inj, torch.bool), f(bhp), f(op, torch.bool)
    chg = np.ones_like(op)
    chg[:, 1:] = (bhp[:, 1:] != bhp[:, :-1]) | (op[:, 1:] != op[:, :-1])       # the deck writes a control only when it changes
    chg = f(chg, torch.bool)

    margin, P_ = float(dc["shut_margin_bar"]), norm.P
    ref_shut = f(op[:, :nt] & inj[:, None] & (ref[f"WWIR_{mode}"][:, :nt] <= 0), torch.bool) if a.shut == "ref" else None
    dist = torch.maximum((ti[:, None] - ti[None]).abs(), (tj[:, None] - tj[None]).abs()) if len(I) <= 5000 else None

    def worst(ex):
        """Wells of positive excess ex that have the largest excess within one subdomain length."""
        k = torch.where(ex > 0)[0]
        d = dist[k][:, k] if dist is not None else torch.maximum((ti[k, None] - ti[None, k]).abs(), (tj[k, None] - tj[None, k]).abs())
        out = torch.zeros_like(ex, dtype=torch.bool)
        out[k[ex[k] >= torch.where(d < P_, ex[k][None], ex.new_zeros(())).amax(1)]] = True
        return out

    def wmaps(t, o):
        b, pm, im = (torch.zeros((nx, ny), device=dev) for _ in range(3))
        w = o & ~tinj
        b[ti[o], tj[o]], pm[ti[w], tj[w]] = tb[o, t], 1.0
        w = o & tinj
        im[ti[w], tj[w]] = 1.0
        return b, pm, im

    def advance(t, p, s, p2, dead):
        """Step t (0-based): p, Sw at its end, flowing wells, updated list of shut injectors, info."""
        dead = ref_shut[:, t] if a.shut == "ref" else dead & ~chg[:, t]
        guess = 2 * p - p2 if dc["init"] == "extrap" and p2 is not None else None
        o = to[:, t] & ~dead
        pn, sn, info = S.step(local, p, s, *wmaps(t, o), guess, **par)
        for _ in range(12 if a.shut == "rule" else 0):
            ex = torch.where(o & tinj, pn[ti, tj] - tb[:, t] - margin, pn.new_full((), -1.0))
            if not bool((ex > 0).any()):
                break
            bad = worst(ex)
            dead, o = dead | bad, o & ~bad
            c = torch.zeros((nx, ny), device=dev)
            c[ti[bad], tj[bad]] = 1.0
            pn, sn, i2 = S.resume(local, *wmaps(t, o), c)
            info = {"iterations": info["iterations"] + i2["iterations"], "sweeps": info["sweeps"] + i2["sweeps"],
                    "ring_change": info["ring_change"] + i2["ring_change"], "converged": i2["converged"]}
        return pn, sn, o, dead, info

    if ref is not None:                                   # does the balance hold for tNavigator's own fields?
        for t in sorted({0, 1, nt // 2, nt - 1}):
            if t + 1 in idx:
                o = f(op[:, t] & (~inj | (ref[f"WWIR_{mode}"][:, t] > 0)), torch.bool)
                CC.set_wells(*wmaps(t, o))
                pr = f(Pr[idx[t + 1]])
                e = CC(pr, f(Sr[idx[t + 1]])) - pr
                logger.info(f"  check of the coarse balance on the tNavigator fields, step {t + 1}: it would move p by {float(e.pow(2).mean().sqrt()):.3f} bar RMS, {float(e.mean()):+.3f} bar mean")
    p0, s0 = torch.full((nx, ny), float(cfg.schedule.p_init_bar), device=dev), torch.full((nx, ny), norm.lo, device=dev)
    none = torch.zeros(len(wells), dtype=torch.bool, device=dev)
    for _ in range(2):                                    # warm-up of the GPU kernels, not timed
        advance(0, p0, s0, None, none)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    p, s, p2, dead = p0, s0, None, none
    maps, pw, sw, ow, infos, dts = {}, [], [], [], [], []
    for t in range(nt):
        if a.true_prev:
            p, s, p2 = f(Pr[idx[t]]), f(Sr[idx[t]]), None
        sync(); c0 = time.perf_counter()
        pn, sn, o, dead, info = advance(t, p, s, p2, dead)
        p2, p, s = p, pn, sn
        pw.append(pn[ti, tj].cpu().numpy()); sw.append(sn[ti, tj].cpu().numpy()); ow.append(o.cpu().numpy())
        sync(); dts.append(time.perf_counter() - c0)
        infos.append(info)
        maps[t + 1] = (pn.cpu().numpy(), sn.cpu().numpy())
        if not info["converged"]:
            logger.warning(f"  step {t + 1}: not converged, largest ring change {info['ring_change'][-1][0]:.2f} bar, {info['ring_change'][-1][1]:.4f} Sw")
        if t < 3 or (t + 1) % 5 == 0 or t + 1 == nt:
            logger.info(f"  step {t + 1:3d}: {info['iterations']:2d} iterations, {info['sweeps']:.2f} sweeps, {dts[-1]:.2f} s, injectors shut {int(dead.sum())}")
    c0 = time.perf_counter()
    pw, sw, ow = (np.stack(x, 1) for x in (pw, sw, ow))
    q = well_rates(pw.astype(float), sw.astype(float), bhp[:, :nt], ow, cf[:, None].astype(float), inj, cfg)
    t_solve = sum(dts) + time.perf_counter() - c0
    mem = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan")
    tt = cfg.times[:nt]
    swp, itn = [i["sweeps"] for i in infos], [i["iterations"] for i in infos]
    logger.info(f"solve {t_solve:.1f} s ({t_solve / nt:.2f} s per step, {np.mean(swp):.2f} sweeps per step); peak GPU memory {mem:.1f} GB")
    np.savez(out / "result.npz", time=tt, wells=np.array(wells), PRESSURE=np.stack([maps[k][0] for k in range(1, nt + 1)]),
             SWAT=np.stack([maps[k][1] for k in range(1, nt + 1)]), open=ow, **{k: v.astype(np.float32) for k, v in zip(Q, q)})
    summ = {"case": a.case, "run_name": a.run_name, "config": dc, "device": gpu, "steps": nt, "subdomains": S.n, "time_s": {"solve": t_solve},
            "gpu_mem_gb": mem, "sweeps": swp, "iterations": itn, "all_converged": all(i["converged"] for i in infos)}

    if ref is not None:
        thr, E = norm.lo + 0.05, {}
        for k in (k for k in range(1, nt + 1) if k in idx):
            ep, es = maps[k][0].astype(float) - Pr[idx[k]], maps[k][1].astype(float) - Sr[idx[k]]
            E[k] = {"p_rmse_bar": float(np.sqrt((ep ** 2).mean())), "p_bias_bar": float(ep.mean()), "p_max_bar": float(np.abs(ep).max()),
                    "sw_rmse": float(np.sqrt((es ** 2).mean())), "sw_mae": float(np.abs(es).mean()), "sw_bias": float(es.mean()),
                    "front_iou": iou(maps[k][1], Sr[idx[k]], thr)}
        summ["fields"] = E
        for k in sorted({min(E), max(E, key=lambda k: E[k]["sw_rmse"]), max(E)}):
            e = E[k]
            logger.info(f"step {k:3d}: p RMSE {e['p_rmse_bar']:.3f}, bias {e['p_bias_bar']:+.3f}, max {e['p_max_bar']:.1f} bar; Sw RMSE {e['sw_rmse']:.4f}, "
                        f"MAE {e['sw_mae']:.4f}, bias {e['sw_bias']:+.4f}; front IoU {e['front_iou']:.4f}")
        qr = [ref[f"{k}_{mode}"][:, :nt] for k in Q]
        summ["rates"], pairs = {}, []
        for nm, x, y in zip(("oil", "water", "injection"), qr, q):
            m = x > 1.0
            pairs.append((nm.capitalize(), x[m], y[m]))
            e = np.abs(y[m] - x[m]) / x[m] if m.any() else np.array([np.nan])
            summ["rates"][nm] = {"median": float(np.median(e)), "p95": float(np.percentile(e, 95)), "cumulative": float(y.sum() / max(x.sum(), 1e-9) - 1)}
            logger.info(f"  {nm:9s} rate vs tNavigator (> 1 m3/d): relative error median {np.median(e):.2e}, P95 {np.percentile(e, 95):.2e}; cumulative {summ['rates'][nm]['cumulative']:+.2e}")
        wc = [x[1].sum(0) / np.maximum(x[0].sum(0) + x[1].sum(0), 1e-9) for x in (qr, q)]
        summ["water_cut_max_error"] = float(np.abs(wc[1] - wc[0]).max())
        shut = lambda w: op[inj, :nt] & (w[inj] <= 0)  # noqa: E731
        A, Bq = shut(qr[2]), shut(q[2])
        logger.info(f"  field water cut: max error {summ['water_cut_max_error']:.4f}; injector steps shut by p > BHP: tNavigator {A.sum()}, L-DDM {Bq.sum()}, both {(A & Bq).sum()}")
        Z = ow[inj] == op[inj, :nt]                                              # wells the L-DDM kept open
        fs = ~Z & ~A
        logger.info(f"  switched off by the L-DDM but injecting in tNavigator: {fs.sum()} well-steps, {fs.any(1).sum()} wells, "
                    f"{100 * qr[2][inj][fs].sum() / qr[2][inj].sum():.1f} % of the injected water")
        summ["false_shut"] = {"well_steps": int(fs.sum()), "wells": int(fs.any(1).sum()), "share_of_injection": float(qr[2][inj][fs].sum() / qr[2][inj].sum())}
        ms = (qr[2][inj] <= 0) & (q[2][inj] > 0) & op[inj, :nt]
        summ["missed_shut"] = {"well_steps": int(ms.sum()), "wells": int(ms.any(1).sum()), "share_of_injection": float(q[2][inj][ms].sum() / q[2][inj].sum())}
        logger.info(f"  shut in tNavigator but injecting in the L-DDM: {ms.sum()} well-steps, {ms.any(1).sum()} wells, {100 * summ['missed_shut']['share_of_injection']:.1f} % of the L-DDM's injected water")
        if nt in idx and 0 in idx and not a.true_prev:
            w = [water_error(Pr[idx[0]], Sr[idx[0]], x, y, z, poro, gcfg, cfg) for x, y, z in ((Pr[idx[nt]], Sr[idx[nt]], qr), (*maps[nt], q))]
            summ["water_balance"] = {"tnavigator": w[0], "l_ddm": w[1]}
            logger.info(f"  approximate water balance error (of the injected water): tNavigator {w[0]:+.2e}, L-DDM {w[1]:+.2e}")
        summ["tnavigator"] = {}
        for md in ("cpu", "gpu"):
            tm = tnav_times(tdir / md / "tnav.log")
            if "solve" in tm:
                summ["tnavigator"][md] = tm
                logger.info(f"tNavigator {md} ({tm.get('gpu', 'CPU')}): solve {tm['solve']} s" +
                            (f"; L-DDM solve is {tm['solve'] / t_solve:.1f} x as fast" if nt == T and dev.type == "cuda" else ""))
        ks = sorted(E)
        pick = sorted({ks[0], ks[len(ks) // 3], ks[2 * len(ks) // 3], ks[-1]})
        fd, wm, px = out / "figures", (I, J, inj), int(dc.get("max_plot_px", 1000))
        ttl = [f"t = {cfg.times[k - 1]:.0f} d" for k in pick]
        plots.compare([Sr[idx[k]] for k in pick], [maps[k][1] for k in pick], ttl, fd / "maps_sw", wm, plots.SW_NORM, "Water saturation (-)", px)
        plots.compare([Pr[idx[k]] for k in pick], [maps[k][0] for k in pick], ttl, fd / "maps_p", wm, None, "Pressure (bar)", px)
        F = lambda x: {"F" + k[1:]: v.sum(0) for k, v in zip(Q, x)}  # noqa: E731
        plots.field_curves(tt, [("tNavigator", "k-", F(qr)), ("L-DDM", "r--", F(q))], fd / "field_rates")
        plots.cross(pairs, fd / "rates", "L-DDM (m³/d)")
        pr = np.where(~inj)[0]
        plots.producers(tt, wells, pr[np.linspace(0, len(pr) - 1, 6).astype(int)], qr, q, fd / "wells")
        plots.history(np.arange(1, nt + 1), swp, itn, E, fd / "history")
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    logger.info(f"written {out}")


if __name__ == "__main__":
    main()
