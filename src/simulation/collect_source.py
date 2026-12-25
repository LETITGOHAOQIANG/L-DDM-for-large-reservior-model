"""
Step 1c - collect the finished source cases into arrays and check the well model.

    python -m src.simulation.collect_source --working_dir s1 [--workers 8]

Written to runs/<wd>/source/data/:
    pressure.npy      (N, T+1, nx, ny) float32 bar, index 0 = initial state (NaN for failed cases)
    wells.npz         time (T,), wells, WOPR / WBHP / WOPT (N, nw, T), ok (N,), wall_time (N,) s,
                      q_peaceman (N, nw, T): CF (p_cell - BHP) / (Bo mu) from the restart pressure
    failed_cases.txt
Checks (source.log): WBHP = control of the open wells, and the Peaceman rate from the cell
pressure vs WOPR. The local solver predicts pressure only; the well rates of the L-DDM are
computed this way, so this is the floor of its rate error.
Figures in runs/<wd>/source/figures/: pressure_SRC_xxxx, wells_WOPR_SRC_xxxx (tNavigator black,
Peaceman red dashed), rate_check (.png + .pdf).
"""

from __future__ import annotations

import argparse
import logging
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.geology.config import GeologyConfig, load_yaml, run_config
from src.simulation import plots
from src.simulation.eclipse import SimulationConfig
from src.simulation.read_case import load_case, wall_time
from src.simulation.wells import connection_factor, peaceman_rate
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)
_G = {}


def _init(wd, config_dir, nx, ny, wells):
    _G["s"] = SimulationConfig(run_config(wd, "simulation.yaml", config_dir))
    _G["shape"], _G["wells"] = (nx, ny), list(wells)


def _read(case_dir):
    if not os.path.exists(os.path.join(case_dir, "DONE")):
        return None
    try:
        r = load_case(case_dir, *_G["shape"], _G["wells"], _G["s"])
        r["wall_time"] = wall_time(case_dir)
        return r
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def main():
    p = argparse.ArgumentParser(description="Collect the simulated source cases")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--config_dir", default="config")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = p.parse_args()

    run = f"runs/{a.working_dir}"
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), run)
    scfg = SimulationConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    src = load_yaml(a.working_dir, "dataset.yaml", a.config_dir)["source"]
    root = gcfg.working_dir / "source"
    out = root / "data"
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(root / "source.log")
    log_section(logger, "Source cases: collect")

    inp = np.load(root / "inputs.npz")
    names = [str(x) for x in inp["names"]]
    wells = [str(x) for x in inp["wells"]]
    I, J = inp["well_i"], inp["well_j"]
    N, T = len(names), int(scfg.schedule.n_steps)
    nx, ny = int(src["nx"]), int(src["ny"])
    nw = len(wells)

    P = np.lib.format.open_memmap(out / "pressure.npy", mode="w+", dtype=np.float32, shape=(N, T + 1, nx, ny))
    W = {k: np.full((N, nw, T), np.nan, np.float32) for k in ("WOPR", "WBHP", "WOPT", "q_peaceman")}
    ok = np.zeros(N, bool)
    wt = np.full(N, np.nan)
    failed, time = [], scfg.times
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init,
                             initargs=(a.working_dir, a.config_dir, nx, ny, wells)) as ex:
        dirs = [str(root / "cases" / nm) for nm in names]
        for k, r in enumerate(ex.map(_read, dirs, chunksize=2)):
            if not isinstance(r, dict):
                failed.append(f"{names[k]}\t{'not finished (no DONE)' if r is None else r}")
                P[k] = np.nan
                continue
            P[k] = r["PRESSURE"]
            for key in ("WOPR", "WBHP", "WOPT"):
                W[key][k] = r[key]
            cf = connection_factor(inp["permx"][k][I, J], gcfg, scfg)[:, None]
            pc = r["PRESSURE"][1:, I, J].T                                   # (nw, T)
            W["q_peaceman"][k] = np.where(inp["open"][k], peaceman_rate(pc, inp["bhp"][k], cf, scfg), 0.0)
            ok[k], wt[k], time = True, r["wall_time"], r["time"]
            if (k + 1) % max(1, N // 10) == 0:
                logger.info(f"  {k + 1}/{N} read")
    P.flush()
    np.savez_compressed(out / "wells.npz", time=time, wells=np.array(wells), ok=ok, wall_time=wt, **W)
    (out / "failed_cases.txt").write_text("\n".join(f.split("\t")[0] for f in failed) + ("\n" if failed else ""))
    logger.info(f"{ok.sum()}/{N} cases collected, {len(failed)} missing / failed")
    for f in failed[:20]:
        logger.info(f"  {f}")
    if failed:
        n = min(len(failed), 25)
        logger.info(f"rerun: cp {out / 'failed_cases.txt'} {root / 'rerun.txt'} ; sbatch --array=1-{n} "
                    f"--export=ALL,WD={a.working_dir},LIST={root / 'rerun.txt'},NTASKS={n} scripts/run_cases.slurm")
    if not ok.any():
        return
    logger.info(f"tNavigator wall time per case: median {np.nanmedian(wt):.0f} s, max {np.nanmax(wt):.0f} s")

    # --- checks ------------------------------------------------------------------------------
    op = inp["open"][ok]
    bhp_err = np.abs(W["WBHP"][ok] - inp["bhp"][ok])[op]
    logger.info(f"WBHP - control (open wells): median {np.median(bhp_err):.3f}, max {bhp_err.max():.3f} bar")
    q, qp = W["WOPR"][ok][op], W["q_peaceman"][ok][op]
    m = q > 1e-3
    rel = np.abs(qp[m] - q[m]) / q[m]
    logger.info(f"Peaceman rate vs WOPR (open, producing): relative error median {np.median(rel):.2e}, "
                f"P95 {np.percentile(rel, 95):.2e}, max {rel.max():.2e}")
    if np.median(rel) > 0.01:
        logger.warning("Peaceman rates differ from WOPR by > 1 %: check the CF formula / PVT interpolation "
                       "against the tNavigator connection factors before training")
    Pok = P[ok]
    logger.info(f"pressure range {np.nanmin(Pok):.1f} - {np.nanmax(Pok):.1f} bar; mean drop over "
                f"{time[-1]:.0f} d: {np.nanmean(Pok[:, 0] - Pok[:, -1]):.1f} bar")
    dP = np.abs(np.diff(Pok, axis=1))
    logger.info(f"|p(t) - p(t-1)| per step: median {np.median(dP):.2f}, P99 {np.percentile(dP, 99):.2f} bar")

    # --- figures -----------------------------------------------------------------------------
    fd = root / "figures"
    k0 = int(np.where(ok)[0][0])
    tt = np.concatenate([[0.0], time])
    plots.pressure_snapshots(P[k0], tt, fd / f"pressure_{names[k0]}", I, J)
    show = [wells[k] for k in np.linspace(0, nw - 1, 9).astype(int)]
    plots.well_curves(time, W["WOPR"][k0], wells, show, fd / f"wells_WOPR_{names[k0]}", "WOPR",
                      extra=W["q_peaceman"][k0], extra_label="Peaceman (cell pressure)")
    plots.well_curves(time, W["WBHP"][k0], wells, show, fd / f"wells_WBHP_{names[k0]}", "WBHP")
    plots.rate_check(W["WOPR"][ok][op], W["q_peaceman"][ok][op], fd / "rate_check")
    logger.info(f"written {out}")
    logger.info(f"next: python -m src.dataset.make_patches --working_dir {a.working_dir}")


if __name__ == "__main__":
    main()
