"""
Read the finished two-phase cases and check them against our well model and water balance.

    python -m src.twophase.collect source --working_dir w1 [--workers 8]
    python -m src.twophase.collect target --working_dir w1 --case TARGET_1000

source  runs/<wd>/source/data/: pressure.npy, swat.npy (N, T+1, nx, ny) float32; wells.npz (ok, wall_time, time,
        WOPR / WWPR / WWIR / WBHP (N, nw, T)); failed_cases.txt
target  runs/<wd>/targets/<case>/reference.npz: PRESSURE_<mode>, SWAT_<mode> (k, nx, ny), p_steps, time, WOPR_<mode> ...
Checks (source.log / targets.log)
    well rates from the cell p and Sw vs WOPR, WWPR, WWIR   -> kr, PVT and connection factors agree
    water in place change vs injected - produced water      -> water balance with rates at the report times only
      (rates change inside a step, so this one is approximate)
"""

from __future__ import annotations

import argparse
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.geology.config import GeologyConfig, load_yaml, run_config
from src.simulation.ecl_io import at_report_steps, find_file, iter_records, read_summary
from src.simulation.read_case import wall_time
from src.twophase import plots
from src.twophase.model import TwoPhaseConfig, bw, connection_factor, well_rates
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)
WELL = ("WOPR", "WWPR", "WWIR", "WBHP")


def read(case_dir, nx, ny, wells, cfg):
    """All report steps: {"time", WOPR.. (nw, T), "PRESSURE", "SWAT" (k, nx, ny), "steps" (k,)}; None if not finished."""
    if not (Path(case_dir) / "DONE").exists():
        return None
    s = cfg.schedule
    T = int(s.n_steps)
    f = {x: find_file(case_dir, x) for x in (".SMSPEC", ".UNSMRY", ".UNRST")}
    miss = [k for k, v in f.items() if v is None]
    if miss:
        raise FileNotFoundError(f"missing {miss} in {case_dir}")
    su = at_report_steps(read_summary(f[".SMSPEC"], f[".UNSMRY"]), float(s.dt_days), T)
    r = {"time": su["TIME"]}
    for k in WELL:                                    # e.g. no WWIR of a producer
        r[k] = np.stack([su.get((k, w), np.zeros(T)) for w in wells]).astype(np.float32)
        if not any((k, w) in su for w in wells):
            raise KeyError(f"{k} not in the summary of {case_dir}")
    maps, seq = {0: {"PRESSURE": np.full((nx, ny), s.p_init_bar, np.float32), "SWAT": np.full((nx, ny), cfg.relperm.swc, np.float32)}}, None
    for kw, _, v in iter_records(f[".UNRST"], skip=("SGAS", "RS", "RV")):
        if kw == "SEQNUM":
            seq = int(v[0])
        elif kw in ("PRESSURE", "SWAT"):
            maps.setdefault(seq, {})[kw] = np.asarray(v, np.float32).reshape(ny, nx).T
    st = sorted(k for k, m in maps.items() if len(m) == 2 and k <= T)
    r["steps"] = np.array(st)
    for kw in ("PRESSURE", "SWAT"):
        r[kw] = np.stack([maps[k][kw] for k in st])
    return r


def _job(x):
    d, nx, ny, wells, path = x
    try:
        r = read(d, nx, ny, wells, TwoPhaseConfig(path))
        if r is not None:
            r["wall"] = wall_time(d)
        return r
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def check(tag, res, poro, permx, bhp, op, inj, I, J, gcfg, cfg):
    """Returns (rows of (name, reference, estimate)), water-balance error (relative to the injected water)."""
    p, s = res["PRESSURE"][1:, I, J].T.astype(float), res["SWAT"][1:, I, J].T.astype(float)
    cf = connection_factor(permx[I, J], gcfg, cfg)[:, None].astype(float)
    q = well_rates(p, s, bhp, op, cf, inj, cfg)
    rows = [("Oil", res["WOPR"], q[0]), ("Water", res["WWPR"], q[1]), ("Injection", res["WWIR"], q[2])]
    g, dt = gcfg.grid, float(cfg.schedule.dt_days)

    def wip(k):
        x = cfg.fluid.c_rock_1_bar * (res["PRESSURE"][k].astype(float) - cfg.schedule.p_init_bar)
        return float((poro * g.dx_m * g.dy_m * g.dz_m * (1 + x + 0.5 * x * x) * res["SWAT"][k] / bw(res["PRESSURE"][k], cfg)).sum())

    net = (res["WWIR"].sum(0, dtype=float) - res["WWPR"].sum(0, dtype=float))
    net = dt * (net[0] + 0.5 * (net[1:] + net[:-1]).sum())          # trapezoid
    return rows, (wip(-1) - wip(0) - net) / (dt * res["WWIR"].sum(dtype=float))


def report(rows):
    for k, nm in enumerate(("oil WOPR", "water WWPR", "injection WWIR")):
        a, b = np.concatenate([r[k][1].ravel() for r in rows]), np.concatenate([r[k][2].ravel() for r in rows])
        m = a > 1.0
        if not m.any():
            logger.info(f"  {nm}: no rate above 1 m3/d")
            continue
        e = np.abs(b[m] - a[m]) / a[m]
        logger.info(f"  {nm} from cell p and Sw: relative error median {np.median(e):.2e}, P95 {np.percentile(e, 95):.2e} (n = {m.sum()})")
        if np.median(e) > 0.01:
            logger.warning(f"  {nm} differs by more than 1 %: check the well model before training")


def main():
    ap = argparse.ArgumentParser(description="Read and check the two-phase cases")
    ap.add_argument("what", choices=["source", "target"])
    ap.add_argument("--working_dir", required=True)
    ap.add_argument("--config_dir", default="config_2p")
    ap.add_argument("--case", default="TARGET_1000")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    path = run_config(a.working_dir, "simulation.yaml", a.config_dir)
    cfg = TwoPhaseConfig(path)
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), f"runs/{a.working_dir}")
    T, tt = int(cfg.schedule.n_steps), np.r_[0.0, cfg.times]
    sub = "source" if a.what == "source" else f"targets/{a.case}"
    root = gcfg.working_dir / sub
    inp = np.load(root / "inputs.npz")
    I, J, inj, wells = inp["well_i"], inp["well_j"], inp["inj"], [str(x) for x in inp["wells"]]
    setup_logging(root / "source.log" if a.what == "source" else gcfg.working_dir / "targets" / "targets.log")
    log_section(logger, f"Two-phase: read {sub}")
    wm = (I, J, inj)

    if a.what == "target":
        nx, ny = inp["permx"].shape
        res, got = {"wells": np.array(wells)}, {}
        for mode in ("cpu", "gpu"):
            r = read(root / mode, nx, ny, wells, cfg)
            if r is None:
                logger.info(f"{mode}: no DONE marker, skipped")
                continue
            got[mode] = r
            res.update({"time": r["time"], "p_steps": r["steps"], f"PRESSURE_{mode}": r["PRESSURE"], f"SWAT_{mode}": r["SWAT"], f"wall_{mode}": wall_time(root / mode)})
            res.update({f"{k}_{mode}": r[k] for k in WELL})
            fr = {"F" + k[1:]: r[k].sum(0, dtype=float) for k in WELL[:3]}
            logger.info(f"{mode}: wall time {res[f'wall_{mode}']:.0f} s; oil {fr['FOPR'][0]:.0f} -> {fr['FOPR'][-1]:.0f} m3/d, final water cut "
                        f"{fr['FWPR'][-1] / max(fr['FWPR'][-1] + fr['FOPR'][-1], 1e-9):.2f}")
            if len(r["steps"]) == T + 1:
                rows, wb = check(mode, r, inp["poro"], inp["permx"], inp["bhp"], inp["open"], inj, I, J, gcfg, cfg)
                report([rows])
                logger.info(f"  approximate water balance error {wb:+.2e} of the injected water")
                plots.snapshots(r["PRESSURE"], r["SWAT"], tt, root / "figures" / f"maps_{mode}", wm)
        if not got:
            raise SystemExit("no finished run")
        if len(got) == 2:
            c, g = got["cpu"], got["gpu"]
            logger.info(f"CPU vs GPU: |dp| max {np.abs(c['PRESSURE'] - g['PRESSURE']).max():.2e} bar, |dSw| max {np.abs(c['SWAT'] - g['SWAT']).max():.2e}, "
                        f"mean {np.abs(c['SWAT'] - g['SWAT']).mean():.1e}; GPU speed-up {res['wall_cpu'] / res['wall_gpu']:.2f}")
        plots.field_curves(tt[1:], [(m.upper(), s, {"F" + k[1:]: got[m][k].sum(0) for k in WELL[:3]}) for m, s in (("cpu", "k-"), ("gpu", "r--")) if m in got],
                           root / "figures" / "field_rates")
        np.savez(root / "reference.npz", **res)
        logger.info(f"written {root / 'reference.npz'}")
        return

    names = [str(x) for x in inp["names"]]
    N, nx, ny = inp["permx"].shape
    (root / "data").mkdir(exist_ok=True)
    A = {k: np.lib.format.open_memmap(root / "data" / f"{k}.npy", mode="w+", dtype=np.float32, shape=(N, T + 1, nx, ny)) for k in ("pressure", "swat")}
    W = {k: np.full((N, len(wells), T), np.nan, np.float32) for k in WELL}
    ok, wt, failed, rows, wb, first = np.zeros(N, bool), np.full(N, np.nan), [], [], [], None
    permx, poro, bhp, op = inp["permx"], inp["poro"], inp["bhp"], inp["open"]
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [(str(root / "cases" / nm), nx, ny, wells, str(path)) for nm in names]
        for k, r in enumerate(ex.map(_job, jobs)):
            if isinstance(r, dict) and len(r["steps"]) != T + 1:
                r = f"restart has only the steps {r['steps'].tolist()}"
            if not isinstance(r, dict):
                failed.append((names[k], r or "not finished (no DONE)"))
                A["pressure"][k], A["swat"][k] = np.nan, np.nan
                continue
            A["pressure"][k], A["swat"][k], ok[k], wt[k] = r["PRESSURE"], r["SWAT"], True, r["wall"]
            for q in WELL:
                W[q][k] = r[q]
            c = check(names[k], r, poro[k], permx[k], bhp[k], op[k], inj, I, J, gcfg, cfg)
            rows.append(c[0]); wb.append(c[1])
            first = k if first is None else first
            if (k + 1) % 10 == 0:
                logger.info(f"  {k + 1}/{N} read")
    for v in A.values():
        v.flush()
    np.savez_compressed(root / "data" / "wells.npz", time=cfg.times, wells=np.array(wells), ok=ok, wall_time=wt, **W)
    (root / "data" / "failed_cases.txt").write_text("".join(f"{n}\n" for n, _ in failed))
    logger.info(f"{ok.sum()}/{N} cases collected")
    for n, e in failed[:20]:
        logger.info(f"  {n}: {e}")
    if failed:
        logger.info(f"finish the missing ones: sbatch --export=ALL,WD={a.working_dir} scripts/run_cases.slurm (finished cases are skipped)")
    if first is None:
        return
    logger.info(f"tNavigator wall time per case: median {np.nanmedian(wt):.0f} s")
    report(rows)
    logger.info(f"  approximate water balance error: median {np.median(np.abs(wb)):.1e}, max {np.max(np.abs(wb)):.1e} of the injected water")
    P, S = A["pressure"][ok], A["swat"][ok]
    fw = np.nansum(W["WWPR"][ok], 1) / np.maximum(np.nansum(W["WWPR"][ok] + W["WOPR"][ok], 1), 1e-9)
    g = gcfg.grid
    pvi = np.nansum(W["WWIR"][ok], (1, 2)) * cfg.fluid.bw * float(cfg.schedule.dt_days) / (poro[ok].sum((1, 2)) * g.dx_m * g.dy_m * g.dz_m)
    logger.info(f"pressure {P.min():.0f} - {P.max():.0f} bar, Sw {S.min():.3f} - {S.max():.3f}; injected pore volumes {pvi.min():.2f} - {pvi.max():.2f}; "
                f"final water cut {fw[:, -1].min():.2f} - {fw[:, -1].max():.2f}")
    fd = root / "figures"
    plots.snapshots(A["pressure"][first], A["swat"][first], tt, fd / f"maps_{names[first]}", wm)
    plots.field_curves(tt[1:], [(names[first], "k-", {"F" + k[1:]: W[k][first].sum(0) for k in WELL[:3]})], fd / f"field_{names[first]}")
    plots.cross([(n, np.concatenate([r[k][1].ravel() for r in rows]), np.concatenate([r[k][2].ravel() for r in rows])) for k, n in enumerate(("Oil", "Water", "Injection"))],
                fd / "rate_check")
    logger.info(f"next: python -m src.twophase.make_patches --working_dir {a.working_dir}")


if __name__ == "__main__":
    main()
